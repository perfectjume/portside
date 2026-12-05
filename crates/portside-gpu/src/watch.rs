//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`portside-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! The title shows one physical page at several addresses, and writes it
//! through one while the card reads it at another. So a block is clean, and
//! known by its bit, only while every view of its page is read-only
//! ([`cover`]): a write through any of them faults, opens them all and takes
//! clean and bit from all of them ([`open`]). A view mapped anew of a page
//! that is guarded elsewhere has the others looked at again
//! ([`views_mapped`]). What we write ourselves is told at one address and
//! counts at all ([`writing`], [`landed_beside`], [`wrote`]). Not so for a
//! page shown in more than [`MANY_VIEWS`] places (what the title shows where
//! it has nothing). `PORTSIDE_VIEW_GUARD=0`: each address for itself, as
//! before.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Bound, RangeBounds};
use std::sync::{Condvar, Mutex, RwLock};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// Log2 of pages per 4 MiB hierarchical watermark chunk (`1 << 6 = 64` pages of 64 KiB = 4 MiB).
pub(crate) const CHUNK_BITS: usize = WrittenTable::CHUNK_BITS;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// The parts of a page.
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All of them.
const WHOLE: u16 = u16::MAX;

/// Whether the parts of a page that the kernel names are kept, and a refresh
/// copies those (`PORTSIDE_PAGE_PARTS=0`: the 64 KiB page, as before).
///
/// The kernel says which 4 KiB pages were written, and a copy took the 64 KiB
/// around each: 29 MB a frame written so were most of 114 MB copied, and as
/// much sent up and hashed again on the card (session play-1125-0203, run
/// cpu-2). What is checked is as before, a page.
fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_PAGE_PARTS").is_none_or(|v| v != "0"))
}

impl Journal {
    /// Page `page` was found written by asking `now`: the parts in `parts`
    /// (a bit each). The asking that found it written before (0: none).
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        let before = self.written.insert(page, now);
        if parts == WHOLE || !parts_on() {
            self.parts.remove(&page);
            return before;
        }
        let all = self.parts.entry(page).or_insert([before; PARTS]);
        for (k, at) in all.iter_mut().enumerate() {
            if parts >> k & 1 != 0 {
                *at = now;
            }
        }
        before
    }

    /// The parts of `page` written by an asking after `taken`.
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        match self.parts.get(&page) {
            Some(all) => all.iter().enumerate().filter(|(_, at)| **at > taken).fold(0, |m, (k, _)| m | 1 << k),
            None => WHOLE,
        }
    }
}

/// 2-level paged flat table mapping 64 KiB page numbers to the asking number
/// that last found them written (`0` = never), with 4 MiB (64-page) and 4 GiB
/// (segment) max-asking summaries matching [`Bits`]'s address-space layout so
/// unchanged ranges are answered in O(1) without B-tree pointer chasing.
struct WrittenTable {
    segs: Option<Box<[Option<Box<WrittenSeg>>; WrittenTable::TOP_SEGS]>>,
    /// Fallback for synthetic page indices >= 128 TiB.
    overflow: BTreeMap<usize, u64>,
}

/// One 4 GiB segment: 65,536 pages of 64 KiB + 1,024 summaries of 4 MiB (64 pages).
#[repr(C)]
struct WrittenSeg {
    seg_max: u64,
    max_4m: [u64; WrittenTable::CHUNKS_PER_SEG],
    pages: [u64; WrittenTable::SEG_PAGES],
}

impl WrittenSeg {
    /// Allocates a zeroed 4 GiB segment directly on the heap without placing
    /// the ~520 KiB struct on the caller's stack.
    fn new_zeroed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        // SAFETY: `WrittenSeg` consists exclusively of `u64` values where all-zero
        // bytes are valid, and `layout.size()` is non-zero.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<Self>();
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        // SAFETY: `ptr` was allocated via the global allocator with `layout`
        // and initialized to valid all-zero `u64` values.
        unsafe { Box::from_raw(ptr) }
    }
}

impl WrittenTable {
    const SEG_BITS: usize = 16;
    /// 65,536 pages of 64 KiB = 4 GiB per segment.
    const SEG_PAGES: usize = 1 << Self::SEG_BITS;
    const SEG_MASK: usize = Self::SEG_PAGES - 1;
    const CHUNK_BITS: usize = 6;
    /// 64 pages of 64 KiB = 4 MiB per summary entry.
    const CHUNK_PAGES: usize = 1 << Self::CHUNK_BITS;
    const CHUNKS_PER_SEG: usize = Self::SEG_PAGES / Self::CHUNK_PAGES;
    /// 32,768 segments × 4 GiB = 128 TiB, matching [`Bits::PIECES`].
    const TOP_SEGS: usize = 1 << 15;
    const MAX_PAGES: usize = Self::TOP_SEGS << Self::SEG_BITS;

    const fn new() -> Self {
        Self {
            segs: None,
            overflow: BTreeMap::new(),
        }
    }

    fn insert(&mut self, page: usize, now: u64) -> u64 {
        if page >= Self::MAX_PAGES {
            return if now == 0 {
                self.overflow.remove(&page).unwrap_or(0)
            } else {
                self.overflow.insert(page, now).unwrap_or(0)
            };
        }
        let seg_idx = page >> Self::SEG_BITS;
        let local = page & Self::SEG_MASK;
        let segs = self.segs.get_or_insert_with(|| {
            let v: Vec<Option<Box<WrittenSeg>>> = (0..Self::TOP_SEGS).map(|_| None).collect();
            v.into_boxed_slice().try_into().ok().expect("TOP_SEGS length matches")
        });
        let seg = segs[seg_idx].get_or_insert_with(WrittenSeg::new_zeroed);
        let old = seg.pages[local];
        seg.pages[local] = now;
        let chunk = local >> Self::CHUNK_BITS;
        if now >= seg.max_4m[chunk] {
            seg.max_4m[chunk] = now;
        } else if old == seg.max_4m[chunk] {
            let base = chunk << Self::CHUNK_BITS;
            seg.max_4m[chunk] = seg.pages[base..base + Self::CHUNK_PAGES].iter().copied().max().unwrap_or(0);
        }
        if now >= seg.seg_max {
            seg.seg_max = now;
        } else if old == seg.seg_max {
            seg.seg_max = seg.max_4m.iter().copied().max().unwrap_or(0);
        }
        old
    }

    #[cfg(test)]
    fn get(&self, page: usize) -> Option<u64> {
        if page >= Self::MAX_PAGES {
            return self.overflow.get(&page).copied();
        }
        let seg = self.segs.as_deref()?[page >> Self::SEG_BITS].as_deref()?;
        let w = seg.pages[page & Self::SEG_MASK];
        (w != 0).then_some(w)
    }

    /// All `(page, asking)` entries in `first..last` with `asking != 0`, in page order.
    fn range_vec(&self, first: usize, last: usize) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        if first >= last {
            return out;
        }
        if let Some(segs) = self.segs.as_deref() {
            let mut p = first;
            let table_end = last.min(Self::MAX_PAGES);
            while p < table_end {
                let seg_idx = p >> Self::SEG_BITS;
                let seg_base = seg_idx << Self::SEG_BITS;
                let seg_end = (seg_base + Self::SEG_PAGES).min(table_end);
                let Some(seg) = segs[seg_idx].as_deref() else {
                    p = seg_end;
                    continue;
                };
                if seg.seg_max == 0 {
                    p = seg_end;
                    continue;
                }
                while p < seg_end {
                    let local = p - seg_base;
                    let chunk = local >> Self::CHUNK_BITS;
                    let chunk_end = (seg_base + ((chunk + 1) << Self::CHUNK_BITS)).min(seg_end);
                    if seg.max_4m[chunk] == 0 {
                        p = chunk_end;
                        continue;
                    }
                    let local_end = chunk_end - seg_base;
                    for (i, &w) in seg.pages[local..local_end].iter().enumerate() {
                        if w != 0 {
                            out.push((p + i, w));
                        }
                    }
                    p = chunk_end;
                }
            }
        }
        if !self.overflow.is_empty() && last > Self::MAX_PAGES {
            let from = first.max(Self::MAX_PAGES);
            out.extend(self.overflow.range(from..last).map(|(&p, &w)| (p, w)));
        }
        out
    }

    /// Whether every page in `first..last` has `last_write <= threshold`.
    fn all_at_most(&self, first: usize, last: usize, threshold: u64) -> bool {
        if first >= last {
            return true;
        }
        if let Some(segs) = self.segs.as_deref() {
            let mut p = first;
            let table_end = last.min(Self::MAX_PAGES);
            while p < table_end {
                let seg_idx = p >> Self::SEG_BITS;
                let seg_base = seg_idx << Self::SEG_BITS;
                let seg_end = (seg_base + Self::SEG_PAGES).min(table_end);
                let Some(seg) = segs[seg_idx].as_deref() else {
                    p = seg_end;
                    continue;
                };
                if seg.seg_max <= threshold {
                    p = seg_end;
                    continue;
                }
                while p < seg_end {
                    let local = p - seg_base;
                    let chunk = local >> Self::CHUNK_BITS;
                    let chunk_end = (seg_base + ((chunk + 1) << Self::CHUNK_BITS)).min(seg_end);
                    if seg.max_4m[chunk] <= threshold {
                        p = chunk_end;
                        continue;
                    }
                    let local_end = chunk_end - seg_base;
                    if seg.pages[local..local_end].iter().any(|&w| w > threshold) {
                        return false;
                    }
                    p = chunk_end;
                }
            }
        }
        if !self.overflow.is_empty() && last > Self::MAX_PAGES {
            let from = first.max(Self::MAX_PAGES);
            if self.overflow.range(from..last).any(|(_, &w)| w > threshold) {
                return false;
            }
        }
        true
    }

    /// Whether every written page `p` in `first..last` has `write <= taken[p - first].max(ranged)`.
    #[cfg_attr(not(test), allow(dead_code))]
    fn all_within(&self, first: usize, last: usize, taken: &[u64], ranged: u64) -> bool {
        if first >= last {
            return true;
        }
        if let Some(segs) = self.segs.as_deref() {
            let mut p = first;
            let table_end = last.min(Self::MAX_PAGES);
            while p < table_end {
                let seg_idx = p >> Self::SEG_BITS;
                let seg_base = seg_idx << Self::SEG_BITS;
                let seg_end = (seg_base + Self::SEG_PAGES).min(table_end);
                let Some(seg) = segs[seg_idx].as_deref() else {
                    p = seg_end;
                    continue;
                };
                if seg.seg_max <= ranged {
                    p = seg_end;
                    continue;
                }
                while p < seg_end {
                    let local = p - seg_base;
                    let chunk = local >> Self::CHUNK_BITS;
                    let chunk_end = (seg_base + ((chunk + 1) << Self::CHUNK_BITS)).min(seg_end);
                    if seg.max_4m[chunk] <= ranged {
                        p = chunk_end;
                        continue;
                    }
                    let local_end = chunk_end - seg_base;
                    for (i, &w) in seg.pages[local..local_end].iter().enumerate() {
                        if w != 0 && w > taken[(p + i) - first].max(ranged) {
                            return false;
                        }
                    }
                    p = chunk_end;
                }
            }
        }
        if !self.overflow.is_empty() && last > Self::MAX_PAGES {
            let from = first.max(Self::MAX_PAGES);
            if self.overflow.range(from..last).any(|(&page, &w)| w > taken[page - first].max(ranged)) {
                return false;
            }
        }
        true
    }

    /// Collects `(page, asking)` for every page `p` in `range.0..range.1`
    /// with `asking != 0 && asking > seen.pages[p - base]`, skipping clean
    /// 4 GiB segments (`seg_max == 0`) and clean 4 MiB chunks via `max_4m`.
    /// Advances `seen.clean_4m` for any 4 MiB chunk whose entire tracked
    /// slice lies inside `full.0..full.1` (no partial boundary pages).
    fn dirty_since(
        &self,
        range: (usize, usize),
        base: usize,
        full: (usize, usize),
        seen: &mut TrackedSeen,
        out: &mut Vec<(usize, u64)>,
    ) {
        let (first, last) = range;
        let (full_first, full_last) = full;
        if first >= last {
            return;
        }
        let tracked_end = base + seen.pages.len();
        if let Some(segs) = self.segs.as_deref() {
            let mut p = first;
            let table_end = last.min(Self::MAX_PAGES);
            while p < table_end {
                let seg_idx = p >> Self::SEG_BITS;
                let seg_base = seg_idx << Self::SEG_BITS;
                let seg_end = (seg_base + Self::SEG_PAGES).min(table_end);
                let Some(seg) = segs[seg_idx].as_deref() else {
                    p = seg_end;
                    continue;
                };
                if seg.seg_max == 0 {
                    p = seg_end;
                    continue;
                }
                while p < seg_end {
                    let local = p - seg_base;
                    let chunk = local >> Self::CHUNK_BITS;
                    let chunk_end = (seg_base + ((chunk + 1) << Self::CHUNK_BITS)).min(seg_end);
                    let global_chunk = (seg_idx << (Self::SEG_BITS - Self::CHUNK_BITS)) + chunk;
                    let c_idx = global_chunk - seen.chunk_base;
                    let m = seg.max_4m[chunk];
                    if m <= seen.clean_4m[c_idx] {
                        p = chunk_end;
                        continue;
                    }
                    let local_end = chunk_end - seg_base;
                    for (i, &w) in seg.pages[local..local_end].iter().enumerate() {
                        if w != 0 {
                            let page = p + i;
                            if w > seen.pages[page - base] {
                                out.push((page, w));
                            }
                        }
                    }
                    let t_lo = (global_chunk << Self::CHUNK_BITS).max(base);
                    let t_hi = ((global_chunk + 1) << Self::CHUNK_BITS).min(tracked_end);
                    if full_first <= t_lo && t_hi <= full_last {
                        seen.clean_4m[c_idx] = m;
                    }
                    p = chunk_end;
                }
            }
        }
        if !self.overflow.is_empty() && last > Self::MAX_PAGES {
            let from = first.max(Self::MAX_PAGES);
            for (&page, &w) in self.overflow.range(from..last) {
                if w > seen.pages[page - base] {
                    out.push((page, w));
                }
            }
        }
    }

    /// Visits every page `p` in `range.0..range.1` that is stale for a shadow
    /// described by `view` and whole-range asking `ranged`: a page is stale iff
    /// `taken == 0 || write > taken`, where `taken = view.pages[p - view.base].max(ranged)`.
    ///
    /// Calls `f(page, taken, write)` in strict ascending page order, skipping
    /// clean 4 GiB segments and clean 4 MiB chunks in O(1) via `max_4m` vs
    /// `view.clean_4m[c_idx].max(ranged)`.
    fn visit_stale(
        &self,
        range: (usize, usize),
        view: &CopiedView<'_>,
        ranged: u64,
        mut f: impl FnMut(usize, u64, u64),
    ) {
        let base = view.base;
        let first = range.0.max(base);
        let last = range.1.min(base + view.pages.len());
        if first >= last {
            return;
        }
        let table_end = last.min(Self::MAX_PAGES);
        let segs = self.segs.as_deref();
        let mut p = first;
        while p < table_end {
            let seg_idx = p >> Self::SEG_BITS;
            let seg_base = seg_idx << Self::SEG_BITS;
            let seg_end = (seg_base + Self::SEG_PAGES).min(table_end);
            let seg = segs.and_then(|s| s[seg_idx].as_deref());
            let seg_max = seg.map_or(0, |s| s.seg_max);
            if ranged != 0 && seg_max <= ranged {
                p = seg_end;
                continue;
            }
            while p < seg_end {
                let local = p - seg_base;
                let chunk = local >> Self::CHUNK_BITS;
                let chunk_end = (seg_base + ((chunk + 1) << Self::CHUNK_BITS)).min(seg_end);
                let global_chunk = (seg_idx << (Self::SEG_BITS - Self::CHUNK_BITS)) + chunk;
                let effective_min = view.clean_4m[global_chunk - view.chunk_base].max(ranged);
                let chunk_max = seg.map_or(0, |s| s.max_4m[chunk]);
                if effective_min != 0 && chunk_max <= effective_min {
                    p = chunk_end;
                    continue;
                }
                if chunk_max == 0 {
                    // `ranged == 0` here (otherwise `effective_min >= ranged > 0 == chunk_max`).
                    for (i, &c) in view.pages[p - base..chunk_end - base].iter().enumerate() {
                        if c == 0 {
                            f(p + i, 0, 0);
                        }
                    }
                } else {
                    let seg = seg.expect("chunk_max > 0 implies segment exists");
                    let local_end = chunk_end - seg_base;
                    for (i, (&w, &c)) in seg.pages[local..local_end]
                        .iter()
                        .zip(&view.pages[p - base..chunk_end - base])
                        .enumerate()
                    {
                        let taken = c.max(ranged);
                        if taken == 0 || w > taken {
                            f(p + i, taken, w);
                        }
                    }
                }
                p = chunk_end;
            }
        }
        if last > Self::MAX_PAGES {
            let from = first.max(Self::MAX_PAGES);
            for page in from..last {
                let w = self.overflow.get(&page).copied().unwrap_or(0);
                let taken = view.pages[page - base].max(ranged);
                if taken == 0 || w > taken {
                    f(page, taken, w);
                }
            }
        }
    }

    /// Short-circuiting variant of [`Self::visit_stale`]: returns `true` iff no
    /// page in `range.0..range.1` is stale, skipping clean 4 MiB chunks in O(1).
    fn all_clean(&self, range: (usize, usize), view: &CopiedView<'_>, ranged: u64) -> bool {
        let base = view.base;
        let (first, last) = range;
        if first >= last {
            return true;
        }
        if first < base || last > base + view.pages.len() {
            return false;
        }
        let table_end = last.min(Self::MAX_PAGES);
        let segs = self.segs.as_deref();
        let mut p = first;
        while p < table_end {
            let seg_idx = p >> Self::SEG_BITS;
            let seg_base = seg_idx << Self::SEG_BITS;
            let seg_end = (seg_base + Self::SEG_PAGES).min(table_end);
            let seg = segs.and_then(|s| s[seg_idx].as_deref());
            let seg_max = seg.map_or(0, |s| s.seg_max);
            if ranged != 0 && seg_max <= ranged {
                p = seg_end;
                continue;
            }
            while p < seg_end {
                let local = p - seg_base;
                let chunk = local >> Self::CHUNK_BITS;
                let chunk_end = (seg_base + ((chunk + 1) << Self::CHUNK_BITS)).min(seg_end);
                let global_chunk = (seg_idx << (Self::SEG_BITS - Self::CHUNK_BITS)) + chunk;
                let effective_min = view.clean_4m[global_chunk - view.chunk_base].max(ranged);
                let chunk_max = seg.map_or(0, |s| s.max_4m[chunk]);
                if effective_min != 0 && chunk_max <= effective_min {
                    p = chunk_end;
                    continue;
                }
                if chunk_max == 0 {
                    if view.pages[p - base..chunk_end - base].contains(&0) {
                        return false;
                    }
                } else {
                    let seg = seg.expect("chunk_max > 0 implies segment exists");
                    let local_end = chunk_end - seg_base;
                    for (&w, &c) in seg.pages[local..local_end]
                        .iter()
                        .zip(&view.pages[p - base..chunk_end - base])
                    {
                        let taken = c.max(ranged);
                        if taken == 0 || w > taken {
                            return false;
                        }
                    }
                }
                p = chunk_end;
            }
        }
        if last > Self::MAX_PAGES {
            let from = first.max(Self::MAX_PAGES);
            for page in from..last {
                let w = self.overflow.get(&page).copied().unwrap_or(0);
                let taken = view.pages[page - base].max(ranged);
                if taken == 0 || w > taken {
                    return false;
                }
            }
        }
        true
    }
}

/// Borrowed view of a shadow's per-page copied askings and 4 MiB chunk watermarks
/// (`clean_4m[c] = min(pages)` over that chunk), passed to [`JournalView::visit_stale`]
/// and [`JournalRead::check_exact_chunks`].
pub(crate) struct CopiedView<'a> {
    pub(crate) base: usize,
    pub(crate) pages: &'a [u64],
    pub(crate) chunk_base: usize,
    pub(crate) clean_4m: &'a [u64],
}

/// Of the pages of a copy that were written after it took them (page number,
/// the asking it took the page at): the parts to take again, a bit for each
/// 4 KiB, in the same order.
#[allow(dead_code)]
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    let j = journal();
    pages.iter().map(|&(page, taken)| j.parts_since(page, taken)).collect()
}

/// Numbers the askings; 0 is "never". Counted up with the journal held
/// (shared will do: what notes an answer holds it alone).
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn next_asking() -> u64 {
    ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// Monotonic counter bumped whenever any watch page is recorded as written in
/// [`JOURNAL`]. Lets callers (such as `stale_under_flights`) skip re-scanning
/// unchanged journal state in O(1).
static JOURNAL_WATERMARK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn bump_journal_watermark() {
    JOURNAL_WATERMARK.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Monotonic watermark bumped whenever any watch page is recorded as
/// modified/written in [`JOURNAL`].
#[allow(dead_code)]
#[inline]
pub(crate) fn journal_watermark() -> u64 {
    JOURNAL_WATERMARK.load(std::sync::atomic::Ordering::Acquire)
}

/// Per-page last-seen askings and 4 MiB chunk watermarks for [`Tracked`].
struct TrackedSeen {
    /// Flat array indexed by `page - base`: last seen asking (`0` = never taken).
    pages: Vec<u64>,
    /// Global 4 MiB chunk index of `clean_4m[0]` (`base >> WrittenTable::CHUNK_BITS`).
    chunk_base: usize,
    /// Observed `WrittenSeg::max_4m` when every tracked page in that 4 MiB chunk
    /// was fully reconciled into `pages`; lets `WrittenTable::dirty_since` skip
    /// unchanged 4 MiB chunks in O(1).
    clean_4m: Vec<u64>,
}

impl TrackedSeen {
    fn new(base: usize, page_count: usize) -> Self {
        let chunk_base = base >> WrittenTable::CHUNK_BITS;
        let chunk_count = if page_count == 0 {
            0
        } else {
            (((base + page_count - 1) >> WrittenTable::CHUNK_BITS) + 1) - chunk_base
        };
        Self {
            pages: vec![0u64; page_count],
            chunk_base,
            clean_4m: vec![0u64; chunk_count],
        }
    }
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    base: usize,
    seen: Mutex<TrackedSeen>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    let base = start / PAGE;
    let page_count = end.div_ceil(PAGE) - base;
    Some(Tracked {
        start,
        end,
        base,
        seen: Mutex::new(TrackedSeen::new(base, page_count)),
    })
}

struct Journal {
    /// Page number → the asking that last found it written.
    written: WrittenTable,
    /// The same for each of a page's sixteen parts ([`KERNEL_PAGE`]), where
    /// the parts are known ([`parts_on`]); a page that is not here was
    /// written whole, as far as anyone knows.
    parts: std::collections::HashMap<usize, [u64; PARTS], std::hash::BuildHasherDefault<PageHash>>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

/// Read by many threads at once (a submission's refreshes run on several),
/// written only to note an answer: the kernel is asked, and view memory
/// guarded, with the range held in [`ASKING`] and not under this lock. Under
/// one lock for all of it those threads ran one at a time: 22 of 96 looks at
/// the submitting thread, and one in six of those at the six threads beside
/// it, found it waiting for that lock (run pooloff1).
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    written: WrittenTable::new(),
    parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
});

fn journal() -> std::sync::RwLockReadGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_read() {
        return j;
    }
    waited(1, || JOURNAL.read().unwrap_or_else(|e| e.into_inner()))
}

fn journal_mut() -> std::sync::RwLockWriteGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_write() {
        return j;
    }
    waited(2, || JOURNAL.write().unwrap_or_else(|e| e.into_inner()))
}

/// Since the last line: waits and nanoseconds of waiting, of all threads, for
/// the ranges held ([`ASKING`]), the journal to read it, the journal to note
/// in it, and the guards (faults of the title's among them).
#[cfg(feature = "diagnostics")]
static WAITS: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];

#[cfg(feature = "diagnostics")]
fn waited<T>(what: usize, f: impl FnOnce() -> T) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let got = f();
    WAITS[what][0].fetch_add(1, Relaxed);
    WAITS[what][1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    got
}

#[cfg(not(feature = "diagnostics"))]
fn waited<T>(_: usize, f: impl FnOnce() -> T) -> T {
    f()
}

/// [`WAITS`], taken, for the log: per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn lock_waits(frames: f64) -> String {
    let of = |what: usize| {
        let [n, ns] = [0, 1].map(|i| WAITS[what][i].swap(0, std::sync::atomic::Ordering::Relaxed));
        format!("{:.0} {:.2} ms", n as f64 / frames, ns as f64 / 1e6 / frames)
    };
    let [locked, waiting, holding, unlocked, opening, fell] =
        std::array::from_fn(|i| FAULTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    format!(
        "ranges held {}, journal read {}, journal noted in {}, guards {}; write faults opened under the guards' lock {locked:.0} \
         ({:.2} ms waiting for it, {:.2} ms holding it), without it {unlocked:.0} ({:.2} ms), going the locked way after all \
         {fell:.0} (PORTSIDE_FAULT_UNLOCKED)",
        of(0),
        of(1),
        of(2),
        of(3),
        waiting / 1e6,
        holding / 1e6,
        opening / 1e6
    )
}

/// The page ranges some thread is asking about: asking forgets what it
/// answers, so until the answer is in the journal no other thread may ask
/// about any of the same pages (it would be told they were not written).
/// Taken before the journal's lock, never under it.
static ASKING: (Mutex<Vec<(usize, usize)>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

/// Page interval(s) held in [`ASKING`] until dropped.
enum Asking {
    One(usize, usize),
    Many(Vec<(usize, usize)>),
}

impl Asking {
    #[inline]
    fn overlaps(held: &[(usize, usize)], first: usize, last: usize) -> bool {
        held.iter().any(|&(a, b)| a < last && first < b)
    }

    fn hold(first: usize, last: usize) -> Asking {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if Self::overlaps(&held, first, last) {
            held = waited(0, || {
                let mut held = held;
                while Self::overlaps(&held, first, last) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held
            });
        }
        held.push((first, last));
        Asking::One(first, last)
    }

    /// Holds only the exact page intervals `spans` (all-or-nothing under
    /// `ASKING`'s mutex so multiple concurrent `hold_many` calls cannot
    /// deadlock) instead of blocking unrelated ranges such as descriptor
    /// heaps synced by `portside-heap-sync`.
    fn hold_many(spans: Vec<(usize, usize)>) -> Asking {
        if spans.is_empty() {
            return Asking::Many(spans);
        }
        if spans.len() == 1 {
            return Self::hold(spans[0].0, spans[0].1);
        }
        let any_overlap = |held: &[(usize, usize)]| {
            spans.iter().any(|&(first, last)| Self::overlaps(held, first, last))
        };
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if any_overlap(&held) {
            held = waited(0, || {
                let mut held = held;
                while any_overlap(&held) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held
            });
        }
        held.extend_from_slice(&spans);
        Asking::Many(spans)
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let remove = |held: &mut Vec<(usize, usize)>, range: (usize, usize)| {
            if let Some(i) = held.iter().position(|&r| r == range) {
                held.swap_remove(i);
            }
        };
        match self {
            Asking::One(first, last) => {
                let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
                remove(&mut held, (*first, *last));
                drop(held);
                ASKING.1.notify_all();
            }
            Asking::Many(spans) => {
                if spans.is_empty() {
                    return;
                }
                let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
                for &r in spans.iter() {
                    remove(&mut held, r);
                }
                drop(held);
                ASKING.1.notify_all();
            }
        }
    }
}

thread_local! {
    /// Room for the kernel's answer.
    static FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The pages of `[first, last)` the kernel says were written since it was
/// last asked, in order, each once, with their written parts; `None` if the range is not write-watched
/// memory of one reservation. The caller holds the range ([`Asking`]).
fn kernel_written(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    FOUND.with(|found| {
        let mut found = found.borrow_mut();
        let mut count = (last - first) * PAGE / KERNEL_PAGE;
        if found.len() < count {
            found.resize(count, 0);
        }
        let mut granularity = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: the answer buffer holds `count` entries.
        let failed = unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
        #[cfg(feature = "diagnostics")]
        {
            tally(10, u64::from(failed));
            tally(11, started.elapsed().as_nanos() as u64);
        }
        if failed {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(12, count as u64);
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, started.elapsed().as_micros() as u64);
            slow(started.elapsed().as_micros() as u64);
            tally(0, 1);
            tally(1, ((last - first) * (PAGE >> 10)) as u64);
        }
        let mut pages: Vec<(usize, u16)> = Vec::new();
        for &at in &found[..count] {
            let (page, part) = (at / PAGE, 1u16 << (at % PAGE / KERNEL_PAGE));
            match pages.last_mut() {
                Some((last, parts)) if *last == page => *parts |= part,
                _ => pages.push((page, part)),
            }
        }
        Some(pages)
    })
}

/// Ranges of one submission closer than this (in 64 KiB pages) are asked about
/// together (`PORTSIDE_AHEAD_GAP_KB` overrides; default 1 MiB). Shrinking from
/// 8 MiB to 1 MiB avoids bridging across unrelated `VirtualAlloc` reservations
/// and triggering cascading failed `GetWriteWatch` syscalls.
fn ahead_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| {
        let bytes = std::env::var("PORTSIDE_AHEAD_GAP_KB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(1 << 20, |kb| kb.saturating_mul(1024));
        bytes / PAGE
    })
}

/// Parses the same-span coalescing gap in bytes from
/// `PORTSIDE_AHEAD_SAME_SPAN_GAP_MB` (MiB) or `PORTSIDE_AHEAD_SAME_SPAN_KB`
/// (KiB), defaulting to 2 MiB (32 blocks of 64 KiB).
fn parse_same_span_gap_bytes(mb: Option<&str>, kb: Option<&str>) -> usize {
    if let Some(bytes) = mb
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|mb| mb.saturating_mul(1 << 20))
    {
        return bytes;
    }
    if let Some(bytes) = kb
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|kb| kb.saturating_mul(1024))
    {
        return bytes;
    }
    2 << 20
}

/// Maximum gap (in 64 KiB pages) coalesced between two ranges proven to lie
/// inside the same already-validated `MEM_WRITE_WATCH` [`ResSpan`]
/// (`PORTSIDE_AHEAD_SAME_SPAN_GAP_MB` or `PORTSIDE_AHEAD_SAME_SPAN_KB` overrides;
/// default 2 MiB = 32 blocks). Keeps kernel `GetWriteWatch` scans tight when
/// active buffers sit far apart inside a large reservation, while still
/// coalescing nearby buffers inside the same reservation.
fn ahead_same_span_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| {
        let mb = std::env::var("PORTSIDE_AHEAD_SAME_SPAN_GAP_MB").ok();
        let kb = std::env::var("PORTSIDE_AHEAD_SAME_SPAN_KB").ok();
        parse_same_span_gap_bytes(mb.as_deref(), kb.as_deref()) / PAGE
    })
}
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Cached `VirtualAlloc` reservation span (in 64 KiB page units, `[first, last)`)
/// lazily populated on `GetWriteWatch` success/failure in [`ask_run_once`] /
/// [`ask_run`] / [`writes_with`]. Allows subsequent submissions to coalesce wider
/// gaps within the same `MEM_WRITE_WATCH` reservation, split along exact
/// reservation boundaries, route known `MEM_MAPPED` views directly to hoisted
/// guarding, and skip non-write-watched reservations without repeating failed
/// kernel syscalls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResSpan {
    first: usize,
    last: usize,
    /// `false` if this reservation is known not to be write-watched (e.g.
    /// `MEM_MAPPED`/`MEM_IMAGE` or a `GetWriteWatch` strictly inside it failed).
    watched: bool,
    /// `true` if this reservation is a `MEM_MAPPED` view tracked by read-only
    /// guards (so `ask_once` hoists guarding even when all blocks were opened).
    is_view: bool,
}

static RESERVATIONS: RwLock<Vec<ResSpan>> = RwLock::new(Vec::new());
static HAS_RESERVATIONS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Exact `(first, last)` page spans that failed `GetWriteWatch` while crossing a
/// reservation boundary or starting in an uncommitted/free hole, so subsequent
/// `ask_once` calls skip re-probing them until `forget_reservations` clears them.
static REFUSED_SPANS: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());
static HAS_REFUSED_SPANS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn cache_refused_span(first: usize, last: usize) {
    if first >= last {
        return;
    }
    let mut refused = REFUSED_SPANS.write().unwrap_or_else(|e| e.into_inner());
    if refused.len() >= 1024 {
        refused.clear();
    }
    let key = (first, last);
    match refused.binary_search(&key) {
        Ok(_) => return,
        Err(pos) => refused.insert(pos, key),
    }
    HAS_REFUSED_SPANS.store(true, std::sync::atomic::Ordering::Release);
}

fn is_known_unwatched(first: usize, last: usize) -> bool {
    if first >= last || !HAS_RESERVATIONS.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let res = RESERVATIONS.read().unwrap_or_else(|e| e.into_inner());
    let idx = res.partition_point(|s| s.last <= first);
    res.get(idx).is_some_and(|s| !s.watched && s.first < last)
}

fn is_known_view(first: usize, last: usize) -> bool {
    if first >= last || !HAS_RESERVATIONS.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let res = RESERVATIONS.read().unwrap_or_else(|e| e.into_inner());
    let idx = res.partition_point(|s| s.last <= first);
    res.get(idx)
        .is_some_and(|s| !s.watched && s.is_view && s.first <= first && last <= s.last)
}

fn is_cached_watched(first: usize, last: usize) -> bool {
    if first >= last || !HAS_RESERVATIONS.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let res = RESERVATIONS.read().unwrap_or_else(|e| e.into_inner());
    let idx = res.partition_point(|s| s.last <= first);
    res.get(idx)
        .is_some_and(|s| s.watched && s.first <= first && last <= s.last)
}

/// Lazily caches the enclosing `MEM_WRITE_WATCH` reservation once after a
/// successful `GetWriteWatch` so subsequent submissions coalesce wider gaps
/// inside that same reservation.
fn ensure_watched_reservation(first: usize, last: usize) {
    if is_cached_watched(first, last) {
        return;
    }
    if let Some((r_first, r_last, is_private, is_mapped)) = query_reservation(first)
        && is_private
        && !is_mapped
        && r_first <= first
        && last <= r_last
    {
        cache_reservation_kind(r_first, r_last, true, false);
    }
}

/// Queries Windows for the `VirtualAlloc` reservation holding `page` (in 64 KiB
/// pages), returning `(first_page, last_page, is_private, is_mapped)`.
fn query_reservation(page: usize) -> Option<(usize, usize, bool, bool)> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let addr = page.checked_mul(PAGE)?;
    // SAFETY: plain data filled in by `VirtualQuery`.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: valid out pointer of the right size.
    let n = unsafe { VirtualQuery(addr as *const _, &mut info, size_of_val(&info)) };
    if n == 0 || info.State == MEM_FREE {
        return None;
    }
    let base = info.AllocationBase as usize;
    if base == 0 {
        return None;
    }
    let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    let end = allocation_end(base, region_end).max(region_end);
    if end <= base {
        return None;
    }
    Some((
        base / PAGE,
        end.div_ceil(PAGE),
        info.Type == MEM_PRIVATE,
        info.Type == MEM_MAPPED,
    ))
}

#[cfg_attr(not(test), allow(dead_code))]
fn cache_reservation(first: usize, last: usize, watched: bool) {
    cache_reservation_kind(first, last, watched, false);
}

fn cache_reservation_kind(first: usize, last: usize, watched: bool, is_view: bool) {
    if first >= last {
        return;
    }
    let mut res = RESERVATIONS.write().unwrap_or_else(|e| e.into_inner());
    if res.len() >= 4096 {
        res.clear();
    }
    let idx = res.partition_point(|s| s.last <= first);
    if let Some(existing) = res.get_mut(idx)
        && existing.first == first
        && existing.last == last
    {
        if watched {
            // Proven by a live succeeding `GetWriteWatch` (self-heals reused addresses).
            existing.watched = true;
            existing.is_view = false;
        } else {
            existing.watched = false;
            existing.is_view |= is_view;
        }
        return;
    }
    res.retain(|s| s.last <= first || s.first >= last);
    let pos = res.partition_point(|s| s.first < first);
    res.insert(
        pos,
        ResSpan {
            first,
            last,
            watched,
            is_view: !watched && is_view,
        },
    );
    HAS_RESERVATIONS.store(true, std::sync::atomic::Ordering::Release);
}

fn forget_reservations(at: usize, len: usize) {
    let first = at / PAGE;
    let last = if len == 0 { 0 } else { at.saturating_add(len).div_ceil(PAGE) };
    if HAS_RESERVATIONS.load(std::sync::atomic::Ordering::Acquire) {
        let mut res = RESERVATIONS.write().unwrap_or_else(|e| e.into_inner());
        if len == 0 {
            res.retain(|s| !(s.first <= first && first < s.last));
        } else {
            res.retain(|s| s.last <= first || s.first >= last);
        }
        if res.is_empty() {
            HAS_RESERVATIONS.store(false, std::sync::atomic::Ordering::Release);
        }
    }
    if HAS_REFUSED_SPANS.load(std::sync::atomic::Ordering::Acquire) {
        let mut refused = REFUSED_SPANS.write().unwrap_or_else(|e| e.into_inner());
        if len == 0 {
            refused.retain(|&(a, b)| !(a <= first && first < b));
        } else {
            refused.retain(|&(a, b)| b <= first || a >= last);
        }
        if refused.is_empty() {
            HAS_REFUSED_SPANS.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Groups sorted `pieces` into runs to ask together, stopping at `gap` across
/// unknown spans (or [`ahead_same_span_gap`] within the same validated
/// `MEM_WRITE_WATCH` reservation), `AHEAD_MAX`, and any cached `VirtualAlloc`
/// reservation boundary, and skipping pieces known to reside in or overlap
/// non-write-watched reservations or previously refused boundary-crossing spans.
fn group_for_ask(pieces: &[(usize, usize)], gap: usize) -> Vec<std::ops::Range<usize>> {
    group_for_ask_with(pieces, gap, ahead_same_span_gap().max(gap))
}

fn group_for_ask_with(pieces: &[(usize, usize)], gap: usize, same_span_gap: usize) -> Vec<std::ops::Range<usize>> {
    let mut groups = Vec::new();
    let max_gap = gap.max(same_span_gap);
    let res = HAS_RESERVATIONS
        .load(std::sync::atomic::Ordering::Acquire)
        .then(|| RESERVATIONS.read().unwrap_or_else(|e| e.into_inner()));
    let refused = HAS_REFUSED_SPANS
        .load(std::sync::atomic::Ordering::Acquire)
        .then(|| REFUSED_SPANS.read().unwrap_or_else(|e| e.into_inner()));
    // Returns `(containing_reservation, overlaps_unwatched)`.
    let classify = |p: (usize, usize)| -> (Option<ResSpan>, bool) {
        if let Some(ref_list) = refused.as_deref()
            && ref_list.binary_search(&p).is_ok()
        {
            return (None, true);
        }
        let Some(res) = res.as_deref() else {
            return (None, false);
        };
        let idx = res.partition_point(|s| s.last <= p.0);
        if let Some(&s) = res.get(idx) {
            if s.first <= p.0 && p.1 <= s.last {
                return (Some(s), !s.watched);
            }
            // Any overlap with a known non-write-watched reservation guarantees
            // `GetWriteWatch` will refuse the whole piece.
            for &ov in &res[idx..] {
                if ov.first >= p.1 {
                    break;
                }
                if !ov.watched {
                    return (None, true);
                }
            }
        }
        (None, false)
    };
    let mut i = 0;
    while i < pieces.len() {
        let (r0, skip0) = classify(pieces[i]);
        if skip0 {
            i += 1;
            continue;
        }
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len() && last.max(pieces[k].1) - first <= AHEAD_MAX {
            let gap_limit = if r0.is_some() { max_gap } else { gap };
            if pieces[k].0 > last.saturating_add(gap_limit) {
                break;
            }
            let (rk, skipk) = classify(pieces[k]);
            if skipk {
                break;
            }
            // Never coalesce across a known reservation boundary; allow wider
            // `same_span_gap` coalescing ONLY within the same already-validated
            // `MEM_WRITE_WATCH` `ResSpan`.
            let allowed_gap = match (r0, rk) {
                (Some(a), Some(b)) if a.first == b.first && a.watched && b.watched => max_gap,
                (Some(a), Some(b)) if a.first != b.first => break,
                (Some(a), None) if pieces[k].1 > a.last => break,
                (None, Some(b)) if first < b.first => break,
                _ => gap,
            };
            if pieces[k].0 > last.saturating_add(allowed_gap) {
                break;
            }
            last = last.max(pieces[k].1);
            k += 1;
        }
        groups.push(i..k);
        i = k;
    }
    groups
}

/// Mirrors `Journal::kept` so callers skip redundant `JOURNAL` locks and
/// allocations while a submission's `ask_once` stands.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a submission's one asking (`ask_once`) currently stands.
pub(crate) fn is_kept() -> bool {
    KEPT.load(std::sync::atomic::Ordering::Acquire)
}

/// Sorts and merges overlapping or adjacent intervals so [`covers_ahead`] can
/// answer containment queries in O(log n).
fn merge_ahead(ahead: &mut Vec<(usize, usize)>) {
    if ahead.len() < 2 {
        return;
    }
    ahead.sort_unstable();
    let mut out = 0usize;
    for i in 1..ahead.len() {
        let (a, b) = ahead[i];
        if a <= ahead[out].1 {
            ahead[out].1 = ahead[out].1.max(b);
        } else {
            out += 1;
            ahead[out] = (a, b);
        }
    }
    ahead.truncate(out + 1);
}

/// Whether sorted, merged `ahead` holds an interval covering `[first, last)`.
#[inline]
fn covers_ahead(ahead: &[(usize, usize)], first: usize, last: usize) -> bool {
    let i = ahead.partition_point(|&(a, _)| a <= first);
    i > 0 && ahead[i - 1].1 >= last
}

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    // The submission's one asking stands ([`ask_once`]): avoid allocating,
    // sorting, or locking the journal.
    if is_kept() {
        return;
    }
    let light_on = light();
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        // Not view memory known by its bits or guarded read-only: the kernel
        // would refuse the asking (and, asked together with others, theirs).
        .filter(|r| {
            if r.0 >= r.1 || published(r.0, r.1) {
                return false;
            }
            let (first, last) = (r.0 / PAGE, r.1.div_ceil(PAGE));
            !(light_on && PROTECTED.any(first, last))
        })
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    if journal().kept {
        return;
    }
    let groups = group_for_ask(&pieces, ahead_gap());
    let spans: Vec<(usize, usize)> = groups
        .iter()
        .filter(|g| g.len() >= 2)
        .map(|g| {
            let s = &pieces[g.clone()];
            (s[0].0, s.iter().map(|p| p.1).max().unwrap_or(s[0].0))
        })
        .collect();
    if spans.is_empty() {
        return;
    }
    let _held = Asking::hold_many(spans);
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    for group in groups {
        ask_run(&pieces[group], &mut asked, &mut written);
    }
    merge_ahead(&mut asked);
    note_hot(&written);
    let mut j = journal_mut();
    j.ahead_asked = next_asking();
    j.ahead = asked;
    let now = j.ahead_asked;
    let any_dirty = !written.is_empty();
    for (page, parts) in written {
        j.note(page, parts, now);
    }
    if any_dirty {
        bump_journal_watermark();
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Whether a thread asks, between a submission's askings, about the memory
/// they found written (`PORTSIDE_ASK_EARLY=<ms>` between its rounds; off
/// unless given: in run cpu-2 the submissions' own askings were none the
/// cheaper for its 650 a frame, 12 to 18 ms where 9 were).
///
/// An asking's cost is the pages it finds written and resets, some 1.4
/// microseconds each, and the title writes 7,000 a frame: the first
/// submission that refreshes its 174 MB heap stood 8 to 10 ms in one call
/// (session play-1125-0203). Asked a little at a time while the title
/// records, the same pages are in the journal when the submission comes, and
/// its own asking finds those written since.
///
/// Nothing is seen later than before: a page goes into the journal as found
/// written by an asking of its own number, as from any thread that asks, and
/// the submission still asks for itself. A page the title writes again after
/// such a round faults once more.
fn early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = match std::env::var("PORTSIDE_ASK_EARLY") {
            Ok(v) => v.trim().parse::<f64>().unwrap_or(2.0),
            Err(_) => 0.0,
        };
        std::time::Duration::try_from_secs_f64(ms / 1000.0).ok().filter(|d| !d.is_zero())
    })
}

/// The pieces of memory (by [`EARLY_PIECE`] pages) that submissions' askings
/// found written lately: how many pages each, halved every round of 64.
static HOT: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());
/// The pieces asked in a round, at most.
const EARLY_MOST: usize = 24;
/// The pages of a piece: 2 MiB.
const EARLY_PIECE: usize = (2 << 20) / PAGE;
/// Told when a submission asked.
static HOT_MOVED: Condvar = Condvar::new();

/// Since the last frame line: pieces asked early, the microseconds of it.
static EARLY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`EARLY`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn early_asks() -> [u64; 2] {
    [0, 1].map(|i| EARLY[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A submission's asking found `written` (pages).
fn note_hot(written: &[(usize, u16)]) {
    let Some(every) = early() else {
        return;
    };
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    for (page, _) in written {
        let n = hot.entry(page / EARLY_PIECE).or_default();
        *n = (*n + 1).min(1 << 10);
    }
    HOT_MOVED.notify_one();
    drop(hot);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("portside-ask-early".into()).spawn(move || ask_early(every));
    });
}

fn ask_early(every: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    // So many rounds without a submission's asking: wait for one.
    const IDLE: u32 = 100;
    let mut round = 0u32;
    let mut idle = 0;
    let mut last = 0u64;
    loop {
        std::thread::sleep(every);
        let pieces: Vec<usize> = {
            let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let now = ASKED.load(Relaxed);
            idle = if now == last { idle + 1 } else { 0 };
            while idle > IDLE {
                hot = HOT_MOVED.wait(hot).unwrap_or_else(|e| e.into_inner());
                idle = 0;
            }
            round += 1;
            if round.is_multiple_of(64) {
                hot.retain(|_, n| {
                    *n /= 2;
                    *n > 0
                });
            }
            // The most written: a piece with a few pages is as dear to ask as
            // one with many.
            let mut most: Vec<(u32, usize)> = hot.iter().filter(|h| *h.1 >= 16).map(|(&p, &n)| (n, p)).collect();
            most.sort_unstable_by(|a, b| b.cmp(a));
            most.into_iter().take(EARLY_MOST).map(|(_, p)| p).collect()
        };
        let began = std::time::Instant::now();
        let mut asked = 0;
        for piece in pieces {
            // (A submission's asking stands: what it holds is answered from
            // the journal, and costs nothing here.)
            if published(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE) {
                continue;
            }
            asked += 1;
            let _ = writes(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE, false);
        }
        EARLY[0].fetch_add(asked, Relaxed);
        EARLY[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        last = ASKED.load(Relaxed);
    }
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    if is_kept() {
        return;
    }
    let mut j = journal_mut();
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`PORTSIDE_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `PORTSIDE_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// How long the thread that prepares submissions (`crate::queue::behind`,
/// `PORTSIDE_ASYNC_SUBMIT`) lets pass, while it has nothing to prepare,
/// between rounds of asking the kernel about the memory that submissions'
/// askings found written lately ([`ask_idle`]): `PORTSIDE_SUBMIT_EARLY=<ms>`
/// (`1`: a millisecond; fractions do). Unset or `0`: no rounds, as before.
/// Needs [`once`].
///
/// The first submission of a frame asked in one go about everything the
/// title wrote while it recorded the frame: 2.5 of the 7.7 ms that
/// submission was prepared in, with the title standing at its present
/// behind it, while the thread had waited 6 ms just before for the title to
/// submit (trace of 2026-11-30). An asking costs mostly the pages it finds
/// written (some 0.6 us a page found, 1.3-2 us a MB looked at). Asked in
/// rounds meanwhile, those pages are in the journal when the submission
/// comes, and its own asking finds those written since the last round.
///
/// Why nothing is lost: a round is an asking like any other thread's
/// ([`dirty_pages_in`], not guarded). Each range is held while the kernel
/// is asked and clears its bits, and what it found is noted in the journal,
/// under a number of its own, before anybody else may ask about it; host
/// copies compare the journal with what they took, whoever asked. The
/// submission still asks about all of its ranges, and so finds whatever was
/// written after a round. A round sets nothing of the submission's one
/// asking ([`ask_once`]'s `ahead`, `kept`), and a range that one stands for
/// is answered from the journal, not asked. Only write-watched memory is
/// asked (spans the kernel answered a submission's asking for): view
/// memory, its guards and their faults, is left to the submission's asking,
/// as before. What a round costs besides its time: a page the title writes
/// again after it is reported again (and faults once more in the kernel).
pub(crate) fn idle_every() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| parse_idle_every(std::env::var("PORTSIDE_SUBMIT_EARLY").ok().as_deref()).filter(|_| once()))
}

/// [`idle_every`] from the variable's text: milliseconds, none if unset, `0`,
/// or not a number.
fn parse_idle_every(raw: Option<&str>) -> Option<std::time::Duration> {
    let ms = raw?.trim().parse::<f64>().ok()?;
    std::time::Duration::try_from_secs_f64(ms / 1000.0).ok().filter(|d| !d.is_zero())
}

/// The submissions' askings ([`ask_once`]) so far: what [`IDLE`] counts in.
static ONCES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// A span no asking found written in this many submissions' askings (two
/// or three frames) is left out of the rounds.
const IDLE_WINDOW: u64 = 64;
/// Spans kept at most.
const IDLE_MOST: usize = 1024;

/// For [`ask_idle`]: spans of 64 KiB pages `[first, last)` that a
/// submission's asking found written, each one the kernel answered for
/// (inside one write-watched reservation), with [`ONCES`] when an asking
/// (a round's too) last found it written; and the page the next round
/// begins at, so that rounds cut short go on where the last one stopped.
static IDLE: Mutex<(BTreeMap<(usize, usize), u64>, usize)> = Mutex::new((BTreeMap::new(), 0));

#[cfg(test)]
thread_local! {
    /// Tests: [`found_written`] is told on this thread without the switch.
    static IDLE_RECORD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a submission's asking tells [`found_written`].
fn idle_recording() -> bool {
    #[cfg(test)]
    if IDLE_RECORD.with(std::cell::Cell::get) {
        return true;
    }
    idle_every().is_some()
}

/// A submission's asking found pages of `[first, last)` written.
fn found_written(first: usize, last: usize) {
    let now = ONCES.load(std::sync::atomic::Ordering::Relaxed);
    let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    idle.0.insert((first, last), now);
    if idle.0.len() > IDLE_MOST {
        idle.0.retain(|_, seen| now.saturating_sub(*seen) <= IDLE_WINDOW);
        while idle.0.len() > IDLE_MOST {
            idle.0.pop_first();
        }
    }
}

/// A round of asking ahead ([`idle_every`]): asks about the spans that
/// askings found written lately, one at a time, each as [`writes`] would
/// (held, asked, noted), until all were asked or `stop` says to stop.
/// Returns the spans asked, those of them found written, and whether it was
/// cut short.
pub(crate) fn ask_idle(stop: &dyn Fn() -> bool) -> (u64, u64, bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let (spans, from) = {
        let now = ONCES.load(Relaxed);
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        idle.0.retain(|_, seen| now.saturating_sub(*seen) <= IDLE_WINDOW);
        let mut spans: Vec<(usize, usize)> = idle.0.keys().copied().collect();
        // (Spans that share a page lie in one reservation: one asking.)
        collapse_strict_pages(&mut spans);
        (spans, idle.1)
    };
    if spans.is_empty() {
        return (0, 0, false);
    }
    let start = spans.partition_point(|s| s.0 < from) % spans.len();
    let (mut asked, mut cut, mut next) = (0, false, from);
    let (mut found, mut gone) = (Vec::new(), Vec::new());
    for k in 0..spans.len() {
        if stop() {
            cut = true;
            break;
        }
        let (first, last) = spans[(start + k) % spans.len()];
        let mark = journal_watermark();
        match dirty_pages_in(first * PAGE, last * PAGE, false, |_, _, _, _| ()) {
            Some(()) => {
                asked += 1;
                // (Or another thread noted something meanwhile: kept a while longer.)
                if journal_watermark() != mark {
                    found.push((first, last));
                }
            }
            // Not write-watched memory of one reservation any more (freed,
            // mapped anew): a submission's asking tells again if it is.
            None => gone.push((first, last)),
        }
        next = last;
    }
    let now = ONCES.load(Relaxed);
    let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    idle.1 = next;
    // (The spans a collapsed one was made of begin inside it.)
    for &(first, last) in &found {
        idle.0.range_mut((first, 0)..(last, 0)).for_each(|(_, seen)| *seen = now.max(*seen));
    }
    for &(first, last) in &gone {
        let keys: Vec<(usize, usize)> = idle.0.range((first, 0)..(last, 0)).map(|(k, _)| *k).collect();
        for k in keys {
            idle.0.remove(&k);
        }
    }
    (asked, found.len() as u64, cut)
}

/// Sorts `list` and collapses identical or strictly-overlapping page intervals
/// (`a < prev.1`), never collapsing merely touching intervals (`a == prev.1`),
/// which may straddle adjacent `VirtualAlloc` reservations.
fn collapse_strict_pages(list: &mut Vec<(usize, usize)>) {
    if list.len() < 2 {
        return;
    }
    list.sort_unstable();
    let mut out = 0usize;
    for i in 1..list.len() {
        let (a, b) = list[i];
        if a < list[out].1 {
            list[out].1 = list[out].1.max(b);
        } else {
            out += 1;
            list[out] = (a, b);
        }
    }
    list.truncate(out + 1);
}

/// Partitions `0..lens.len()` into up to `n_workers` load-balanced buckets
/// using Longest Processing Time first (LPT) scheduling.
fn partition_lpt(lens: &[usize], n_workers: usize) -> Vec<Vec<usize>> {
    if lens.is_empty() || n_workers == 0 {
        return Vec::new();
    }
    let n = n_workers.min(lens.len());
    let mut order: Vec<usize> = (0..lens.len()).collect();
    order.sort_unstable_by_key(|&i| std::cmp::Reverse(lens[i]));
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut loads: Vec<usize> = vec![0; n];
    for idx in order {
        let w = (0..n).min_by_key(|&k| loads[k]).unwrap_or(0);
        buckets[w].push(idx);
        loads[w] += lens[idx];
    }
    buckets
}

/// Whether a submission's one asking ([`ask_once`]) asks about the groups
/// that lie in one write-watched reservation one after the other, on one
/// thread, and spreads over threads only what lies in different
/// reservations (`PORTSIDE_ASK_BY_RESERVATION=0`: groups spread by their
/// size alone, as before; on by default).
///
/// The kernel answers the askings of one reservation at most two at a time
/// (`askings_of_one_reservation_wait_for_each_other`, i9-13900K, E-cores):
/// four threads asking at once about four 16 MB parts of one reservation,
/// 24 us each alone, ended at 29-32, 30-36, 31-94 and 63-165 us, the
/// threads' time 1.6-3.4 times the 96 us of one thread asking them in turn,
/// and the last end 0.7-1.7 times; parts 256 MB apart no better (43, 76, 112,
/// 153 us for 23 alone), and with 500 pages written in each part worse
/// (69-295 us, 46 alone). Four reservations asked at once ended at 27-38 us.
/// (Nor did an asking hold up a `VirtualProtect` of other memory.) The
/// title's GPU memory is a few reservations of gigabytes, and a submission's
/// asking spread the groups of one over up to four threads: in timeline2 the
/// askings were 3.8 ms a frame of the threads' time within 1.4 ms in which
/// any was under way, their ends one after the other.
///
/// Why no write is missed: only which thread asks about which group, and
/// in what order, changes. Every group is asked as before (the same pages,
/// the same reset of the kernel's bits), with all of the asking's ranges
/// held from before the first kernel call until the answers are noted, all
/// under the one number of the asking, as before. Which reservation a group
/// lies in is taken from what earlier askings noted ([`RESERVATIONS`]); a
/// stale note only puts a group on another thread.
fn by_reservation() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_ASK_BY_RESERVATION").is_none_or(|v| v != "0"))
}

/// The groups of an asking (`spans`: page ranges in order, apart) as jobs
/// for threads: with `together`, the groups of one reservation known to be
/// write-watched are one job, in order ([`by_reservation`]); every other
/// group is a job of its own.
fn reservation_jobs(spans: &[(usize, usize)], together: bool) -> Vec<Vec<usize>> {
    if !together || spans.len() < 2 || !HAS_RESERVATIONS.load(std::sync::atomic::Ordering::Acquire) {
        return (0..spans.len()).map(|i| vec![i]).collect();
    }
    let res = RESERVATIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut jobs: Vec<Vec<usize>> = Vec::with_capacity(spans.len());
    let mut last = None;
    for (i, &(first, end)) in spans.iter().enumerate() {
        let idx = res.partition_point(|s| s.last <= first);
        let key = res.get(idx).filter(|s| s.watched && s.first <= first && end <= s.last).map(|s| s.first);
        // (A reservation is one stretch of addresses: its groups come on end.)
        match jobs.last_mut() {
            Some(job) if key.is_some() && key == last => job.push(i),
            _ => jobs.push(vec![i]),
        }
        last = key;
    }
    jobs
}

/// The groups `spans` of an asking on `n_workers` threads: [`partition_lpt`]
/// of the jobs ([`reservation_jobs`]), each thread's groups in its jobs'
/// order.
fn plan_by_jobs(spans: &[(usize, usize)], jobs: &[Vec<usize>], n_workers: usize) -> Vec<Vec<usize>> {
    let lens: Vec<usize> = jobs.iter().map(|job| job.iter().map(|&g| spans[g].1 - spans[g].0).sum()).collect();
    partition_lpt(&lens, n_workers)
        .into_iter()
        .map(|bucket| bucket.into_iter().flat_map(|j| jobs[j].iter().copied()).collect())
        .collect()
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) in one `Asking::hold_many()` + one journal update (including
/// standalone write-watched ranges AND hoisted `MEM_MAPPED` view ranges so
/// `portside-wide` workers never convoy on `GUARDS` + `JOURNAL.write()`), and
/// lets that asking stand until [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    ONCES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    ask_once_end();
    let light_on = light();
    // Convert valid byte ranges to 64 KiB page intervals and sort/merge
    // identical or strictly-overlapping spans BEFORE scanning the four
    // published/dirty bitmaps, `PROTECTED`, and `RESERVATIONS`.
    let mut raw: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|&&(start, end)| start < end)
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if raw.is_empty() {
        return;
    }
    collapse_strict_pages(&mut raw);
    // `raw` is already sorted and strictly non-overlapping, so partitioning into
    // `view_pieces` and `pieces` preserves both invariants without a second sort.
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    let mut view_pieces: Vec<(usize, usize)> = Vec::new();
    for (first, last) in raw {
        if light_on && published_blocks(first, last) {
            continue;
        }
        if light_on && (PROTECTED.any(first, last) || is_known_view(first, last)) {
            view_pieces.push((first, last));
        } else {
            pieces.push((first, last));
        }
    }

    let groups = if pieces.is_empty() {
        Vec::new()
    } else {
        group_for_ask(&pieces, ahead_gap())
    };
    let spans: Vec<(usize, usize)> = groups
        .iter()
        .map(|g| {
            let s = &pieces[g.clone()];
            (s[0].0, s.iter().map(|p| p.1).max().unwrap_or(s[0].0))
        })
        .collect();
    if spans.is_empty() && view_pieces.is_empty() {
        return;
    }
    if !view_pieces.is_empty() && soft().is_none() {
        for &(first, last) in &view_pieces {
            materialize(first * PAGE, (last - first) * PAGE);
        }
    }
    let mut hold_spans: Vec<(usize, usize)> = Vec::with_capacity(spans.len() + view_pieces.len());
    hold_spans.extend_from_slice(&spans);
    hold_spans.extend_from_slice(&view_pieces);
    merge_ahead(&mut hold_spans);

    const PARALLEL_MIN_GROUPS: usize = 2;
    const PARALLEL_MIN_PAGES: usize = (2 << 20) / PAGE;
    const PARALLEL_MAX_WORKERS: usize = 4;
    let total_pages: usize = spans.iter().map(|&(a, b)| b - a).sum();
    // (One job per group without `PORTSIDE_ASK_BY_RESERVATION`: as before.)
    let jobs = reservation_jobs(&spans, by_reservation());
    let n_gww = if groups.len() >= PARALLEL_MIN_GROUPS && total_pages >= PARALLEL_MIN_PAGES {
        jobs.len().min(PARALLEL_MAX_WORKERS)
    } else if !groups.is_empty() {
        1
    } else {
        0
    };
    let has_views = !view_pieces.is_empty();
    let n_tasks = n_gww + usize::from(has_views);
    // Capture calling-thread guard policy once so `guard_many_with` observes the
    // exact same `rest`/`unlocked` settings even when dispatched on a worker thread.
    let guard_rest = if has_views { rest() } else { std::time::Duration::ZERO };
    let guard_unlocked = has_views && unlocked();
    let _held = Asking::hold_many(hold_spans);
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    let (view_asked, view_written, view_publishable) = if n_tasks >= 2 {
        // Overlap `guard_many_with(&view_pieces)` (task 0, started immediately on
        // the calling thread with zero wakeup latency) with up to 4 LPT-balanced
        // `GetWriteWatch` buckets on `portside-wide` (a reservation's groups in
        // one, [`by_reservation`]). Both sides touch disjoint
        // page intervals (held together in `_held`) and disjoint Rust locks
        // (`GUARDS` vs `RESERVATIONS`/`REFUSED_SPANS`), with a single `JOURNAL`
        // commit after the barrier.
        let buckets: Vec<Vec<usize>> = if n_gww == 1 {
            vec![(0..groups.len()).collect()]
        } else {
            plan_by_jobs(&spans, &jobs, n_gww)
        };
        let gww_results: Vec<Mutex<(Vec<(usize, usize)>, Vec<(usize, u16)>)>> =
            (0..n_gww).map(|_| Mutex::new((Vec::new(), Vec::new()))).collect();
        let view_result = Mutex::new((Vec::new(), Vec::new(), Vec::new()));
        crate::shadow::wide_each_ref(n_tasks, &|task| {
            if has_views && task == 0 {
                *view_result.lock().unwrap_or_else(|e| e.into_inner()) =
                    guard_many_with(&view_pieces, guard_rest, guard_unlocked);
                return;
            }
            let w = task - usize::from(has_views);
            let mut local_asked = Vec::new();
            let mut local_written = Vec::new();
            for &g_idx in &buckets[w] {
                ask_run_once(&pieces[groups[g_idx].clone()], &mut local_asked, &mut local_written);
            }
            *gww_results[w].lock().unwrap_or_else(|e| e.into_inner()) = (local_asked, local_written);
        });
        for slot in gww_results {
            let (a, w) = slot.into_inner().unwrap_or_else(|e| e.into_inner());
            asked.extend(a);
            written.extend(w);
        }
        view_result.into_inner().unwrap_or_else(|e| e.into_inner())
    } else if has_views {
        guard_many_with(&view_pieces, guard_rest, guard_unlocked)
    } else {
        for group in groups {
            ask_run_once(&pieces[group], &mut asked, &mut written);
        }
        (Vec::new(), Vec::new(), Vec::new())
    };
    note_hot(&written);
    asked.extend(view_asked);
    merge_ahead(&mut asked);
    {
        let mut j = journal_mut();
        let now = next_asking();
        j.ahead_asked = now;
        let any_dirty = !written.is_empty() || !view_written.is_empty();
        for (page, parts) in written {
            j.note(page, parts, now);
        }
        for page in view_written {
            j.note(page, WHOLE, now);
        }
        if any_dirty {
            bump_journal_watermark();
        }
        let kept = !asked.is_empty();
        j.kept = kept;
        KEPT.store(kept, std::sync::atomic::Ordering::Release);
        j.ahead = asked;
    }
    // Publish newly-clean view blocks while `_held` still owns their ranges
    // (mirrors `writes_with`), so parallel `refresh_front` workers hit lock-free
    // `PUBLISHED` / `j.ahead` with zero `GUARDS` or `JOURNAL.write()` contention.
    if light_on && !view_publishable.is_empty() {
        publish(&view_publishable);
    }
}

/// On a failed coalesced `GetWriteWatch` over `pieces` (`pieces.len() >= 2`),
/// lazily caches the underlying `VirtualAlloc` reservation boundaries and
/// returns the split index (`None` if all pieces lie inside one reservation
/// whose `GetWriteWatch` just failed, proving it is not write-watched).
fn split_by_reservation(pieces: &[(usize, usize)]) -> Option<usize> {
    if let Some((r_first, r_last, is_private, is_mapped)) = query_reservation(pieces[0].0) {
        if pieces.iter().all(|p| p.0 >= r_first && p.1 <= r_last) {
            cache_reservation_kind(r_first, r_last, false, is_mapped);
            return None;
        }
        cache_reservation_kind(r_first, r_last, is_private, is_mapped);
        if let Some((b_first, b_last, b_private, b_mapped)) = query_reservation(pieces[pieces.len() - 1].0)
            && (b_first != r_first || b_last != r_last)
        {
            cache_reservation_kind(b_first, b_last, b_private, b_mapped);
        }
        let cut = pieces.partition_point(|p| p.1 <= r_last);
        if cut > 0 && cut < pieces.len() {
            return Some(cut);
        }
    }
    Some(pieces.len() / 2)
}

/// Like [`ask_run`], but also asks a standalone range (`pieces.len() == 1`)
/// once so `ask_once` covers it without a second `Asking::hold_all()` pass.
fn ask_run_once(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.is_empty() {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        ensure_watched_reservation(first, last);
        // (Asked again in rounds while the line is idle, `PORTSIDE_SUBMIT_EARLY`.)
        if !pages.is_empty() && idle_recording() {
            found_written(first, last);
        }
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    if pieces.len() < 2 {
        match query_reservation(first) {
            Some((r_first, r_last, is_private, is_mapped)) => {
                if r_first <= first && last <= r_last {
                    cache_reservation_kind(r_first, r_last, false, is_mapped);
                } else {
                    cache_reservation_kind(r_first, r_last, is_private, is_mapped);
                    cache_refused_span(first, last);
                }
            }
            None => cache_refused_span(first, last),
        }
        return;
    }
    let Some(cut) = split_by_reservation(pieces) else {
        return;
    };
    let (a, b) = pieces.split_at(cut);
    ask_run_once(a, asked, written);
    ask_run_once(b, asked, written);
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    if !is_kept() {
        return;
    }
    let mut j = journal_mut();
    if j.kept {
        j.kept = false;
        KEPT.store(false, std::sync::atomic::Ordering::Release);
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    if len == 0 || !is_kept() {
        return;
    }
    let mut j = journal_mut();
    if !j.kept {
        return;
    }
    let now = next_asking();
    // What is copied from now on counts as copied after these writes (fork
    // PR 410): answers older than the writes in them made every refresh
    // until the next asking copy the pages again.
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.note(page, WHOLE, now);
    }
    for (_, others) in elsewhere(at, len) {
        for other in others {
            j.note(other / PAGE, WHOLE, now);
        }
    }
    bump_journal_watermark();
}

/// The blocks of `[at, at + len)` whose pages the title shows at other
/// addresses too, and there.
pub(crate) fn elsewhere(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() || len == 0 {
        return Vec::new();
    }
    crate::inplace::shown_elsewhere(at / BLOCK * BLOCK, at.saturating_add(len))
}

/// One kernel asking for `pieces` (page ranges in order); by reservation
/// boundaries (or halves) if it fails, as a run across two reservations or into
/// memory that is not write-watched does. A piece alone is left to [`writes`].
/// Adds what was asked to `asked` and the pages found written to `written`.
fn ask_run(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        ensure_watched_reservation(first, last);
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    let Some(cut) = split_by_reservation(pieces) else {
        return;
    };
    let (a, b) = pieces.split_at(cut);
    ask_run(a, asked, written);
    ask_run(b, asked, written);
}

/// Borrowed read-only view of [`Journal`] passed to callbacks of
/// [`dirty_pages_in`] and [`asked_in`].
pub(crate) struct JournalView<'a>(&'a Journal);

impl JournalView<'_> {
    /// Visits every stale page in `range.0..range.1` using 4 MiB chunk watermarks
    /// (`view.clean_4m`), calling `f(page, taken, write)` in ascending page order.
    pub(crate) fn visit_stale(
        &self,
        range: (usize, usize),
        view: &CopiedView<'_>,
        ranged: u64,
        f: impl FnMut(usize, u64, u64),
    ) {
        self.0.written.visit_stale(range, view, ranged, f);
    }

    /// Returns `true` iff no page in `range.0..range.1` is stale for `view`/`ranged`.
    pub(crate) fn all_clean(&self, range: (usize, usize), view: &CopiedView<'_>, ranged: u64) -> bool {
        self.0.written.all_clean(range, view, ranged)
    }

    /// The 4 KiB parts (16-bit mask) of 64 KiB `page` written after asking `taken`.
    pub(crate) fn parts_since(&self, page: usize, taken: u64) -> u16 {
        self.0.parts_since(page, taken)
    }
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
#[allow(dead_code)]
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    covers_ahead(&j.ahead, first, last).then(|| (j.ahead_asked, j.written.range_vec(first, last)))
}

/// Like [`asked`], inspecting the held [`Journal`] directly via [`JournalView`]
/// without materializing `range_vec`.
pub(crate) fn asked_in<R>(
    start: usize,
    end: usize,
    read: impl FnOnce(&JournalView<'_>, usize, usize, u64) -> R,
) -> Option<R> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    covers_ahead(&j.ahead, first, last).then(|| read(&JournalView(&j), first, last, j.ahead_asked))
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_with(start, end, guarded, |j, first, last, now| (now, j.written.range_vec(first, last)))
}

/// Like [`writes`], letting callers inspect the held [`Journal`] directly via
/// [`JournalView::visit_stale`] and 4 MiB chunk watermarks without allocating
/// `range_vec` or re-acquiring `JOURNAL` for `parts_since`.
pub(crate) fn dirty_pages_in<R>(
    start: usize,
    end: usize,
    guarded: bool,
    read: impl FnOnce(&JournalView<'_>, usize, usize, u64) -> R,
) -> Option<R> {
    writes_with(start, end, guarded, |j, first, last, now| read(&JournalView(j), first, last, now))
}

/// Core of [`writes`] that lets callers inspect the held [`Journal`] directly
/// (e.g. [`Tracked::take`] using [`WrittenTable::dirty_since`]) without
/// materializing every ever-written page via `range_vec`.
fn writes_with<R>(
    start: usize,
    end: usize,
    guarded: bool,
    read: impl FnOnce(&Journal, usize, usize, u64) -> R,
) -> Option<R> {
    // Guarding asks Windows about the pages and protects them: a lazy view
    // is none to it yet. (Not so a view in the books alone, which is
    // guarded there: [`use_soft_views`].)
    if guarded && soft().is_none() {
        materialize(start, end.saturating_sub(start));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // Asked ahead with the submission's other ranges: the journal has it.
    {
        let j = journal();
        if covers_ahead(&j.ahead, first, last) {
            return Some(read(&j, first, last, j.ahead_asked));
        }
    }
    // Read-only since an asking noted it: the bits first, then the journal.
    if guarded && published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        let j = journal();
        return Some(read(&j, first, last, next_asking()));
    }
    // Asked, and the answer noted, with the range held: nothing else asks
    // about any of it in between.
    let _range = Asking::hold(first, last);
    {
        let j = journal();
        if covers_ahead(&j.ahead, first, last) {
            return Some(read(&j, first, last, j.ahead_asked));
        }
    }
    // Re-check lock-free published bits after acquiring `Asking::hold`: another
    // thread may have just finished guarding and publishing this range.
    if guarded && published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        let j = journal();
        return Some(read(&j, first, last, next_asking()));
    }
    let mut guards_asked = false;
    let mut publishable: Vec<usize> = Vec::new();
    // (View memory read-only by our hand, or cached as a non-write-watched
    // reservation: skip the doomed `GetWriteWatch` syscall and go straight to `guard_inner`.)
    let protected_refused = guarded && light() && PROTECTED.any(first, last);
    let cache_refused = guarded && !protected_refused && is_known_unwatched(first, last);
    let refused = protected_refused || cache_refused;
    let pages = match if refused { None } else { kernel_written(first, last) } {
        Some(pages) => {
            // Self-heal any stale non-watched reservation entry if an allocation
            // was freed and reused without notifying `title_memory_freed`.
            if is_known_unwatched(first, last) {
                forget_reservations(first * PAGE, (last - first) * PAGE);
            }
            pages
        }
        None => {
            if !refused
                && let Some((r_first, r_last, is_private, is_mapped)) = query_reservation(first)
                && (!is_private || (r_first <= first && last <= r_last))
            {
                cache_reservation_kind(r_first, r_last, false, is_mapped);
            }
            if !guarded {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let guarded_res = guard_inner(first * PAGE, last * PAGE);
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let us = guarding.elapsed().as_micros() as u64;
                add(C::GuardUs, us);
                if guarded_res.is_some() {
                    add(C::Watches, 1);
                    add(C::WatchUs, us);
                    slow(us);
                }
            }
            match guarded_res {
                Some((written, to_publish)) => {
                    guards_asked = true;
                    publishable = to_publish;
                    written.into_iter().map(|p| (p, WHOLE)).collect::<Vec<_>>()
                }
                None if cache_refused => {
                    // Self-heal if a previously cached non-watched reservation was
                    // freed and reused as `MEM_WRITE_WATCH` without `title_memory_freed`.
                    forget_reservations(first * PAGE, (last - first) * PAGE);
                    let Some(pages) = kernel_written(first, last) else {
                        if let Some((r_first, r_last, is_private, is_mapped)) = query_reservation(first)
                            && (!is_private || (r_first <= first && last <= r_last))
                        {
                            cache_reservation_kind(r_first, r_last, false, is_mapped);
                        }
                        return None;
                    };
                    pages
                }
                None => return None,
            }
        }
    };
    if pages.is_empty() {
        // Nothing to note: the others may go on reading.
        let j = journal();
        return Some(read(&j, first, last, next_asking()));
    }
    let answer = {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &pages {
            j.note(page, parts, now);
        }
        bump_journal_watermark();
        read(&j, first, last, now)
    };
    // Noted: what the guards made clean of it is known by its bits from
    // now on. (The range is still held: no other asking of any of it came
    // between.)
    if guards_asked && light() && !publishable.is_empty() {
        publish(&publishable);
    }
    Some(answer)
}

/// Outcome of a fast-path check against a held [`JournalRead`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FastCheck {
    /// Range is covered by `PUBLISHED` or `ahead` and no page has a journal write
    /// newer than `taken_at`.
    Unchanged,
    /// Range is neither `PUBLISHED` nor covered by `ahead` (an asking is required).
    NotCovered,
    /// Range is covered, but at least one page has a write newer than `taken_at`
    /// (or `taken_at == 0`), so caller must inspect exact per-page `copied`/`ranged`.
    MaybeDirty,
}

/// Shared read guard over [`JOURNAL`] so worker chunks check dozens of shadows
/// under a single `RwLock::read` instead of acquiring it per shadow.
///
/// Soundness: because `JOURNAL.write()` is mutually exclusive with this read
/// guard, no asking can finish noting writes and publish them while this guard
/// is held; checking [`published`] inside the guard is therefore linearizable.
pub(crate) struct JournalRead(std::sync::RwLockReadGuard<'static, Journal>);

/// Holds `JOURNAL.read()` once across `f`. Callers must NOT call [`writes`] or
/// any function that takes `JOURNAL.write()` inside `f`.
pub(crate) fn with_journal<R>(f: impl FnOnce(&JournalRead) -> R) -> R {
    let guard = JournalRead(journal());
    f(&guard)
}

impl JournalRead {
    /// Fast-path check when the caller already knows a uniform lower bound
    /// `taken_at` after which every byte of `[start, end)` was copied (`0` if unknown).
    pub(crate) fn check_since(&self, start: usize, end: usize, taken_at: u64) -> FastCheck {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        let known = published(start, end);
        #[cfg(feature = "diagnostics")]
        if known {
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 1);
        }
        if !known && !covers_ahead(&self.0.ahead, first, last) {
            return FastCheck::NotCovered;
        }
        if taken_at != 0 && self.0.written.all_at_most(first, last, taken_at) {
            FastCheck::Unchanged
        } else {
            FastCheck::MaybeDirty
        }
    }

    /// Exact per-page check once [`Self::check_since`] returned [`FastCheck::MaybeDirty`]
    /// (coverage was already confirmed by `check_since`).
    #[allow(dead_code)]
    pub(crate) fn check_exact(&self, start: usize, end: usize, base: usize, copied: &[u64], ranged: u64) -> bool {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
            return false;
        };
        (ranged != 0 || taken.iter().all(|&at| at != 0)) && self.0.written.all_within(first, last, taken, ranged)
    }

    /// Exact per-page check using 4 MiB `clean_4m` watermarks to skip clean chunks in O(1).
    pub(crate) fn check_exact_chunks(&self, start: usize, end: usize, view: &CopiedView<'_>, ranged: u64) -> bool {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        self.0.written.all_clean((first, last), view, ranged)
    }
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let take_parts = crate::toggled!("PORTSIDE_TAKE_PARTS");
        writes_with(from, to, true, |j, first, last, _| {
            // Pages wholly covered by `[from, to)` relative to `[self.start, self.end)`:
            // keep partial boundary pages dirty so a later take reads the rest.
            let full_first = if (first * PAGE).max(self.start) >= from { first } else { first + 1 };
            let full_last = if last > first && (last * PAGE).min(self.end) <= to {
                last
            } else {
                last.saturating_sub(1)
            };
            let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
            let mut dirty = Vec::new();
            j.written.dirty_since((first, last), self.base, (full_first, full_last), &mut seen, &mut dirty);
            if dirty.is_empty() {
                return Vec::new();
            }
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            for (page, write) in dirty {
                let idx = page - self.base;
                let last_seen = seen.pages[idx];
                if last_seen >= write || (page * PAGE).max(from) >= ((page + 1) * PAGE).min(to) {
                    continue;
                }
                if (full_first..full_last).contains(&page) {
                    seen.pages[idx] = write;
                }
                // Of a page taken before, the parts written since, where they are
                // known (`PORTSIDE_TAKE_PARTS=0`: the page).
                let mut parts = if last_seen == 0 || !take_parts {
                    WHOLE
                } else {
                    j.parts_since(page, last_seen)
                };
                while parts != 0 {
                    let p_first = parts.trailing_zeros() as usize;
                    let past = p_first + (!(parts >> p_first)).trailing_zeros() as usize;
                    parts &= if past >= PARTS { 0 } else { u16::MAX << past };
                    let (start, end) = (
                        (page * PAGE + p_first * KERNEL_PAGE).max(from),
                        (page * PAGE + past.min(PARTS) * KERNEL_PAGE).min(to),
                    );
                    if start >= end {
                        continue;
                    }
                    match ranges.last_mut() {
                        Some((_, prev_end)) if *prev_end == start => *prev_end = end,
                        _ => ranges.push((start, end)),
                    }
                }
            }
            ranges
        })
        .unwrap_or_default()
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether the refreshes of host copies go the light way
/// (`PORTSIDE_LIGHT_REFRESH=0`: as before): view memory nothing wrote since
/// it was last asked about is known by its bits ([`PUBLISHED`]), a copy
/// nothing of whose range changed is told so before any thread is woken
/// for it (`crate::host`, `Shadow::nothing_new`), and the ends of a range,
/// pages the range holds in part, are not copied again at every refresh
/// (`Shadow::copy_stale`).
///
/// A frame asked about view memory some 1,500 times, for nearly all of it
/// to hear that nothing was written, on up to seven threads at once, each
/// asking under the guards' one lock and behind [`ASKING`]'s: 94 ms a frame
/// of all threads' time (run record-1), most of it waiting.
pub(crate) fn light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_LIGHT_REFRESH").is_none_or(|v| v != "0"))
}

/// A bit per block of the address space, in pieces made when first needed
/// and never let go.
struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; Bits::PIECES]);

/// The bits of 4 GiB.
type BitsPiece = [std::sync::atomic::AtomicU64; Bits::WORDS];

impl Bits {
    const WORDS: usize = 1 << 10;
    /// Blocks covered by one 4 GiB piece (`WORDS * 64`).
    const IN_PIECE: usize = Bits::WORDS * 64;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 15;

    const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    #[inline]
    fn piece_by_idx(&self, piece_idx: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(piece_idx)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `swap_on`, which is never freed.
        unsafe { piece.as_ref() }
    }

    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        self.piece_by_idx(word / Bits::WORDS)
    }

    fn set(&self, block: usize) {
        self.swap_on(block);
    }

    /// Sets it; whether it was set already (so too of a block outside the
    /// address space, which has no bit).
    fn swap_on(&self, block: usize) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return true;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        let bit = 1 << (block % 64);
        self.piece(word).is_none_or(|piece| piece[word % Bits::WORDS].fetch_or(bit, SeqCst) & bit != 0)
    }

    /// Sixty-four of them.
    fn word(&self, word: usize) -> u64 {
        self.piece(word).map_or(0, |piece| piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst))
    }

    /// Whether it was set, and is no more.
    fn take(&self, block: usize) -> bool {
        self.any(block, block + 1) && {
            let (word, bit) = (block / 64, 1 << (block % 64));
            self.piece(word)
                .is_some_and(|piece| piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
        }
    }

    fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            // Ahead of the protection's change, and seen by whoever the
            // writer tells of its write.
            piece[word % Bits::WORDS].fetch_and(!(1 << (block % 64)), std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Clears those of `[first, last)`.
    fn clear_all(&self, first: usize, last: usize) {
        // (No bit past the address space's end.)
        let last = last.min(Bits::PIECES * Bits::WORDS * 64);
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    piece[word % Bits::WORDS].fetch_and(!mask, std::sync::atomic::Ordering::SeqCst);
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
    }

    /// Whether a bit of `[first, last)` is set.
    fn any(&self, first: usize, last: usize) -> bool {
        let last = last.min(Bits::PIECES * Bits::IN_PIECE);
        let mut block = first;
        while block < last {
            let piece_idx = block / Bits::IN_PIECE;
            let piece_end = ((piece_idx + 1) * Bits::IN_PIECE).min(last);
            let Some(piece) = self.piece_by_idx(piece_idx) else {
                block = piece_end;
                continue;
            };
            while block < piece_end {
                let word = (block % Bits::IN_PIECE) / 64;
                let until = (((block / 64) + 1) * 64).min(piece_end);
                let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
                if piece[word].load(std::sync::atomic::Ordering::SeqCst) & mask != 0 {
                    return true;
                }
                block = until;
            }
        }
        false
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    #[allow(dead_code)]
    fn all(&self, first: usize, last: usize) -> bool {
        if first >= last || last > Bits::PIECES * Bits::IN_PIECE {
            return false;
        }
        let mut block = first;
        while block < last {
            let piece_idx = block / Bits::IN_PIECE;
            let piece_end = ((piece_idx + 1) * Bits::IN_PIECE).min(last);
            let Some(piece) = self.piece_by_idx(piece_idx) else {
                return false;
            };
            while block < piece_end {
                let word = (block % Bits::IN_PIECE) / 64;
                let until = (((block / 64) + 1) * 64).min(piece_end);
                let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
                if piece[word].load(std::sync::atomic::Ordering::Acquire) & mask != mask {
                    return false;
                }
                block = until;
            }
        }
        true
    }
}

/// The blocks that are read-only by our hand, not written since, and of
/// which the journal holds every write from before that: for those, what
/// [`writes`] answers is in the journal, and neither the kernel, nor the
/// guards' lock, nor [`ASKING`] need be asked.
///
/// Why that is so: a block's bit is set under the guards' lock while the
/// block is clean, by the asking that made it clean, after that asking noted
/// in the journal what it found ([`publish`]). It is cleared under the same
/// lock, before the block becomes writable again ([`open`]) or is forgotten
/// ([`title_memory_remapped`]). So while the bit is set nothing can have
/// written the block through this address, and who sees the bit and looks
/// at the journal after that finds every earlier write in it. A write that
/// comes while the bit is looked at is no different from one that comes just
/// after an asking: the next asking finds the block open.
///
/// So too for the blocks of placeholders that were copied as zeros
/// (`Guards::held`): nothing can be there before the runtime maps it, and
/// it tells of that ([`title_memory_remapped`]) before the title is.
static PUBLISHED: Bits = Bits::new();

/// The blocks read-only by our hand, or about to be: set under the guards'
/// lock ahead of the protection, cleared under it when the block is open
/// again. Who finds none set has no guard to open and need not wait for the
/// lock ([`writing`]): some 700 pieces a frame are landed in memory that is
/// no view.
static PROTECTED: Bits = Bits::new();

/// The blocks the title's bytes were put in beside their guards
/// ([`put_beside`]) and that no asking has told as written since. Such a
/// block is as it was else: read-only, clean, and an asking that finds its
/// bit here takes the bit and tells it as written.
///
/// The bit is set when the bytes are in, at every view of the page, and
/// [`PUBLISHED`]'s is cleared after that. So an asking either finds the bit
/// or came before the title's thread went on from its write; and who takes
/// the bit reads the bytes after.
///
/// A write fault that opens a block without the guards' lock
/// ([`open_unlocked`]) sets it as well, for the block and for every other
/// view of its page, before the block can be written: those are told as
/// written by the next asking that finds them, as these are, whatever the
/// guards' notes of them still say. A change of what the address shows
/// ([`title_memory_remapped`], [`title_memory_unmapping`]) forgets the bit:
/// the block is told as written then anyway.
static BESIDE: Bits = Bits::new();

/// The blocks a write fault is opening, or has opened, without the guards'
/// lock ([`open_unlocked`]), until the next holder of the lock has brought
/// the guards' notes of them up to date ([`settle`]); the fault that sets a
/// block's bit owns it, and a fault that finds it set goes the locked way.
/// Such a block is told as written at every asking and left as it is: it is
/// not made read-only, nor noted clean or published, nor counted read-only
/// for another view of its page ([`protect_alias`]).
///
/// Why no write is missed: the fault sets this bit and [`BESIDE`]'s, and
/// clears [`PUBLISHED`]'s, all before the block is writable. Until the notes
/// are settled the guards may still have the block read-only and clean: who
/// relies on those notes under the lock (an asking, [`publish`], a guard of
/// another view) looks at this bit first, and who notes the block published
/// looks at it after, and takes the note back if it is set, as for
/// `BESIDE`. Whoever asks by the bits alone finds `PUBLISHED`'s cleared or
/// `BESIDE`'s set, as for bytes put in beside the guard. The fault is
/// settled under the lock by whoever takes it next, before anything else
/// (`guards`): a write the title makes after the fault, and before it asks
/// for anything to be taken, is in the guards' notes when the asking is.
static OPENING: Bits = Bits::new();

/// The blocks of [`OPENING`] whose protection the fault has changed already:
/// writable now. Set after the `VirtualProtect`, cleared by the settle before
/// `OPENING` is; while `OPENING` is set nothing guards the block again (that
/// takes the lock, which settles first). Another thread's fault on the block
/// meanwhile looks at this bit instead of asking the system (`VirtualQuery`)
/// over and over, which held up the very `VirtualProtect` it waited for: a
/// convoy on the address space's lock among the title's threads.
static OPEN_DONE: Bits = Bits::new();

/// The other views of the pages of the blocks in [`OPENING`]: written by way
/// of a view a fault opened, and read-only still. Told as written at every
/// asking, and not noted clean or published, until the fault is settled,
/// which takes their clean notes.
static TOLD: Bits = Bits::new();

/// The blocks in `Guards::aliased`, for a fault that takes no lock: one that
/// finds its block's bit here tells the other views of its page as written,
/// as [`open`] does; one that does not, opens its block alone. The bit is
/// set before [`protect_alias`] looks at [`OPENING`]'s, and a fault sets that
/// before it looks here: of a fault and a guard that counts the block
/// read-only for another view, one sees the other.
static ALIASED: Bits = Bits::new();

/// A block a write fault opened without the guards' lock, when, the other
/// views of its page it told as written ([`TOLD`]), and [`hot`] as the
/// faulting thread found it.
struct Opened {
    block: usize,
    at: std::time::Instant,
    others: Vec<usize>,
    hot: Option<std::time::Duration>,
}

/// Those whose notes are not settled yet ([`settle`]), and how many.
static OPENED: Mutex<Vec<Opened>> = Mutex::new(Vec::new());
static TO_SETTLE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether a write fault opens a guarded block without the guards' lock
/// (`PORTSIDE_FAULT_UNLOCKED=1`; off unless asked for, or flipped while the
/// title runs by `PORTSIDE_AB`).
///
/// Under the lock the title's threads waited for it more than they did
/// anything else in a fault: of 281 ms in the handler in 14 frames of play
/// (2,729 faults), 252 ms were waits for the guards' lock, up to 5 ms at a
/// time, most of them behind other faults that were waiting too, the rest
/// behind refreshes guarding; the faults themselves took 8 microseconds at
/// the median (timeline tl.190; tl.130 and tl2's tl.185 the same). Here the
/// fault changes the protection and the bits itself, and the guards' notes
/// of the block are brought up to date by the next holder of the lock
/// ([`settle`]); [`OPENING`] says why that misses nothing. A fault on a
/// block another thread is opening waits for that one (100 microseconds at
/// most), and one with every view of its page to open
/// (`PORTSIDE_OPEN_ONE_VIEW=0`) goes the locked way.
fn unlocked() -> bool {
    #[cfg(test)]
    if UNLOCKED_IN_TEST.get() {
        return true;
    }
    crate::asked_for!("PORTSIDE_FAULT_UNLOCKED")
}

#[cfg(test)]
thread_local! {
    /// [`unlocked`], for this thread's faults.
    static UNLOCKED_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Diagnostics, since the last line: write faults opened under the lock,
/// nanoseconds waiting for it, nanoseconds holding it; opened without it,
/// nanoseconds of that; and those that went the locked way after all.
#[cfg(feature = "diagnostics")]
static FAULTS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Opens guarded block `block` for a write fault without the guards' lock
/// ([`unlocked`]); whether it is writable now. `false`: the caller opens it
/// under the lock, as before, with nothing changed here but what that does
/// again (another thread is opening it, every view is to be opened, or its
/// protection could not be changed).
fn open_unlocked(block: usize) -> bool {
    use std::sync::atomic::Ordering::{Relaxed, SeqCst};
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    if OPENING.swap_on(block) {
        return false;
    }
    // (Looked at after the bit above is set: see `ALIASED`.)
    let others: Vec<usize> = if ALIASED.any(block, block + 1) {
        if !open_one_view() {
            // Nothing done yet: as if the bit had never been set.
            OPENING.clear(block);
            return false;
        }
        crate::inplace::pages_of(block * BLOCK).into_iter().map(|page| page / BLOCK).filter(|&other| other != block).collect()
    } else {
        Vec::new()
    };
    // All told as written before the first can be.
    for &other in &others {
        TOLD.set(other);
        BESIDE.set(other);
    }
    BESIDE.set(block);
    for &other in &others {
        PUBLISHED.clear(other);
    }
    PUBLISHED.clear(block);
    put_count(block).store(0, Relaxed);
    let at = std::time::Instant::now();
    let mut old = 0;
    // SAFETY: a block we made read-only.
    let mut done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) } != 0;
    if done && !matches!(old, PAGE_READONLY | PAGE_READWRITE) {
        // Not what we left there (as in `unguard`): other memory's, which
        // keeps its protection.
        // SAFETY: as above.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
        done = false;
    }
    if done {
        OPEN_DONE.set(block);
    }
    #[cfg(feature = "diagnostics")]
    let told = others.len();
    // After the protection: who settles it may let the block be guarded again.
    {
        let mut opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
        opened.push(Opened { block, at, others, hot: hot() });
        TO_SETTLE.store(opened.len(), SeqCst);
    }
    #[cfg(feature = "diagnostics")]
    {
        tally(8, at.elapsed().as_nanos() as u64);
        if done {
            let ns = began.elapsed().as_nanos() as u64;
            FAULTS[3].fetch_add(1, Relaxed);
            FAULTS[4].fetch_add(ns, Relaxed);
            crate::faultbook::note(crate::faultbook::What::Unlocked, block, told, ns);
        }
    }
    done
}

/// Brings into the guards' notes the blocks faults opened without their lock
/// ([`open_unlocked`]): as [`open`] and [`unguard`] do for a block a write
/// fault opened, but for the protection, which is changed already. Done by
/// whoever takes the lock, before anything else ([`guards`]).
fn settle(g: &mut Guards) {
    use std::sync::atomic::Ordering::SeqCst;
    if TO_SETTLE.load(SeqCst) == 0 {
        return;
    }
    let opened = {
        let mut opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
        TO_SETTLE.store(0, SeqCst);
        std::mem::take(&mut *opened)
    };
    for Opened { block, at, mut others, hot } in opened {
        if g.aliased.contains(block) {
            if others.is_empty() {
                // Guarded with its other views after the fault looked: they
                // were not clean then (one is made so only with every other
                // view read-only and none being opened), and are not now.
                others = crate::inplace::pages_of(block * BLOCK)
                    .into_iter()
                    .map(|page| page / BLOCK)
                    .filter(|&other| other != block)
                    .collect();
            }
            g.unalias(block);
        }
        for &other in &others {
            g.clean.remove(other);
            PUBLISHED.clear(other);
        }
        if g.protected.remove(block) {
            g.clean.remove(block);
            PUBLISHED.clear(block);
            PROTECTED.clear(block);
        }
        g.opened_at(block, at, hot);
        // (Another fault may have told the same views: they are not clean
        // now, and its own block keeps them so, `protect_alias`.)
        for &other in &others {
            TOLD.clear(other);
        }
        OPEN_DONE.clear(block);
        OPENING.clear(block);
    }
}

/// Whether a block of `[first, last)` is being opened by a fault without the
/// guards' lock, or is another view of such a block's page, and the guards'
/// notes of it are not settled yet.
fn unsettled(first: usize, last: usize) -> bool {
    OPENING.any(first, last) || TOLD.any(first, last)
}

/// How much was put into a block beside its guard since it was last told as
/// written (`crate::titlewrite::MOST`), by a few bits of its number.
static PUT: [std::sync::atomic::AtomicU32; 1 << 13] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 13];

fn put_count(block: usize) -> &'static std::sync::atomic::AtomicU32 {
    &PUT[block % PUT.len()]
}

/// Whether [`put_beside`] put it there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Beside {
    Done,
    /// The block has had its share.
    Full,
    /// Not guarded, or there is no other way to its page, or the runtime is
    /// changing a mapping.
    Cannot,
}

/// Whether a block of `[at, at + len)` is (or is about to be) read-only by
/// our hand. `len` is not 0.
#[inline]
pub(crate) fn guards_any(at: usize, len: usize) -> bool {
    PROTECTED.any(at / BLOCK, (at.saturating_add(len) - 1) / BLOCK + 1)
}

/// The title's bytes for a guarded block, put in by `put` at our own view of
/// the same page: it is given what to add to an address of the block (as by
/// `wrapping_add`). `weight`: how much of the block's share it is.
pub(crate) fn put_beside(block: usize, weight: u32, put: impl FnOnce(usize)) -> Beside {
    use std::sync::atomic::Ordering::Relaxed;
    // (Being opened by a fault that took no lock: guarded no more.)
    if !light() || !view_guard() || !PROTECTED.any(block, block + 1) || OPENING.any(block, block + 1) {
        return Beside::Cannot;
    }
    let count = put_count(block);
    if count.load(Relaxed) + weight > crate::titlewrite::MOST {
        return Beside::Full;
    }
    // No mapping changes until all is told: a view of the page that came
    // after the look at them would not be.
    let Some(_reading) = title_memory_reading_now() else {
        return Beside::Cannot;
    };
    let Some((page, shown)) = crate::inplace::beside_page(block * BLOCK) else {
        return Beside::Cannot;
    };
    put(page.wrapping_sub(block * BLOCK));
    count.fetch_add(weight, Relaxed);
    for view in shown.iter().filter(|&&view| view != 0) {
        BESIDE.set(view / BLOCK);
    }
    for view in shown.iter().filter(|&&view| view != 0) {
        PUBLISHED.clear(view / BLOCK);
    }
    Beside::Done
}

/// A faulting store of the title's leaves `block` as it is: whether it may be
/// left out (until that has been so often, since the block was taken, that
/// the faults cost more than opening it).
pub(crate) fn nothing_put(block: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let count = put_count(block);
    count.load(Relaxed) < crate::titlewrite::MOST && count.fetch_add(1, Relaxed) < crate::titlewrite::MOST
}

/// The title is about to write block by block around `at`: as by a fault.
pub(crate) fn opened_for_writing(at: usize) {
    let mut g = guards();
    if open(&mut g, at, at + 1) != 0 {
        g.opened(at / BLOCK);
    }
}

/// An asking made blocks of `pages` clean and noted them in the journal.
fn publish(pages: &[usize]) {
    let g = guards();
    for &page in pages {
        if (g.clean.contains(page) || g.held.contains(page)) && !unsettled(page, page + 1) {
            PUBLISHED.set(page);
            // (Put there since, or opened by a fault since: whoever did
            // clears the bit after this is set, or its own bit is found
            // here.)
            if BESIDE.any(page, page + 1) || unsettled(page, page + 1) {
                PUBLISHED.clear(page);
            }
        }
    }
}

/// Whether placeholders are known for what they are (`PORTSIDE_KNOWN_HOLES=0`:
/// every hole is looked at at every asking, as before).
///
/// Most ranges asked about have holes, reservations the title maps its pages
/// into as it streams (231,000 regions, 1,125 of a frame's 1,530 asked view
/// ranges, run next1-1). Such a range was never known whole: each asking put
/// a question to Windows for each of its holes, under the guards' lock, and
/// 111 ms a frame of all threads' time went into waiting for that lock.
fn known_holes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_KNOWN_HOLES").is_none_or(|v| v != "0") && light())
}

/// Whether `block` lies in a placeholder: a reservation in which pages come
/// to be only by mapping a view (or an allocation) in its place, which an
/// ordinary commit cannot do.
fn placeholder(block: usize) -> bool {
    /// `MEMORY_REGION_INFORMATION` (ntddk).
    #[repr(C)]
    #[derive(Default)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtQueryVirtualMemory(
            process: *mut std::ffi::c_void,
            at: *const std::ffi::c_void,
            class: u32,
            out: *mut std::ffi::c_void,
            len: usize,
            returned: *mut usize,
        ) -> i32;
    }
    // (Class 3 answers with the kind of memory in that word, not the flags.)
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    let mut region = Region::default();
    // SAFETY: the answer's room and its size.
    let status = unsafe {
        NtQueryVirtualMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            (block * BLOCK) as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    status >= 0 && region.region_type & PLACEHOLDER_RESERVATION != 0
}

/// The runtime gave the title memory at `[at, at + len)`, allocated or
/// committed: what was known of holes there is asked again.
pub fn title_memory_allocated(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    forget_reservations(at, len);
    if !known_holes() {
        return;
    }
    let mut g = guards();
    let blocks: Vec<usize> = g.held.range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).collect();
    for block in blocks {
        g.held.remove(block);
        PUBLISHED.clear(block);
    }
}

/// Once a frame: a hundredth of the known holes are looked at, in case one
/// was filled with nobody telling ([`title_memory_allocated`],
/// [`title_memory_remapped`]), which no title we know does.
pub(crate) fn look_at_holes() {
    const PARTS: usize = 100;
    if !known_holes() {
        return;
    }
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let blocks: Vec<usize> = {
        let g = guards();
        let from = FROM.load(std::sync::atomic::Ordering::Relaxed);
        let part: Vec<usize> = g.held.range(from..).take(g.held.len() / PARTS + 1).collect();
        FROM.store(part.last().map_or(0, |b| b + 1), std::sync::atomic::Ordering::Relaxed);
        part
    };
    let mut until = 0;
    for block in blocks {
        if block >= until {
            until = uncommitted_end(block);
        }
        if block >= until {
            // (Or unmapped memory was mapped since the part was taken: told
            // already, and forgotten.)
            let mut g = guards();
            if g.held.remove(block) {
                PUBLISHED.clear(block);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        address = format_args!("{:#x}", block * BLOCK),
                        "a placeholder of the title's was filled with nobody telling (PORTSIDE_KNOWN_HOLES=0 asks every time)"
                    );
                });
            }
        }
    }
}

/// Whether a block of `[start, end)` is view memory read-only by our hand:
/// the kernel keeps no written pages of it and would refuse an asking.
pub(crate) fn guarded(start: usize, end: usize) -> bool {
    PROTECTED.any(start / BLOCK, end.div_ceil(BLOCK))
}

/// Fast, conservative lock-free check returning whether any guarded watch
/// block (`PROTECTED`, including blocks currently being made read-only)
/// intersects `[start, end)`. Never returns `false` while any overlapping
/// block is read-only by our hand.
#[inline]
pub(crate) fn any_guarded(start: usize, end: usize) -> bool {
    if start >= end {
        return false;
    }
    PROTECTED.any(start / BLOCK, end.div_ceil(BLOCK))
}

/// Lock-free check that every block in `[first, last)` is in [`PUBLISHED`] and
/// none is in [`BESIDE`], [`OPENING`], or [`TOLD`].
///
/// Memory ordering: every update to [`PUBLISHED`] is a `SeqCst` RMW, and every
/// writer (`put_beside`, `open_unlocked`) sets its dirty bit(s) (`SeqCst` RMW)
/// strictly before clearing `PUBLISHED` (`SeqCst` RMW). Reading `PUBLISHED`
/// with `Acquire` strictly before loading the dirty piece pointers and dirty
/// words with `Acquire` therefore preserves full happens-before soundness (any
/// `publish()` that re-sets `PUBLISHED` after a dirty clear chains via its
/// `SeqCst` RMW into our `Acquire` load) without 3x `SeqCst` overhead or a
/// lossy combined dirty bitmap (whose concurrent clear could race with
/// `OPENING`/`TOLD` sets).
fn published_blocks(first: usize, last: usize) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    if first >= last || last > Bits::PIECES * Bits::IN_PIECE {
        return false;
    }
    let mut block = first;
    while block < last {
        let piece_idx = block / Bits::IN_PIECE;
        let piece_end = ((piece_idx + 1) * Bits::IN_PIECE).min(last);
        let Some(pub_piece) = PUBLISHED.piece_by_idx(piece_idx) else {
            return false;
        };
        let mut b = block;
        while b < piece_end {
            let word = (b % Bits::IN_PIECE) / 64;
            let until = (((b / 64) + 1) * 64).min(piece_end);
            let mask = (u64::MAX >> (64 - (until - b))) << (b % 64);
            if pub_piece[word].load(Acquire) & mask != mask {
                return false;
            }
            b = until;
        }
        // Loaded strictly AFTER `pub_piece` so any newly allocated dirty piece
        // published before `PUBLISHED` was re-set is guaranteed visible here.
        let beside = BESIDE.piece_by_idx(piece_idx);
        let opening = OPENING.piece_by_idx(piece_idx);
        let told = TOLD.piece_by_idx(piece_idx);
        match (beside, opening, told) {
            (None, None, None) => {}
            // Default fast path when `PORTSIDE_FAULT_UNLOCKED=0`: `OPENING` and
            // `TOLD` never allocate pieces, so scan `BESIDE` with zero branches.
            (Some(beside), None, None) => {
                let mut b = block;
                while b < piece_end {
                    let word = (b % Bits::IN_PIECE) / 64;
                    let until = (((b / 64) + 1) * 64).min(piece_end);
                    let mask = (u64::MAX >> (64 - (until - b))) << (b % 64);
                    if beside[word].load(Acquire) & mask != 0 {
                        return false;
                    }
                    b = until;
                }
            }
            _ => {
                let mut b = block;
                while b < piece_end {
                    let word = (b % Bits::IN_PIECE) / 64;
                    let until = (((b / 64) + 1) * 64).min(piece_end);
                    let mask = (u64::MAX >> (64 - (until - b))) << (b % 64);
                    let mut dirty = 0u64;
                    if let Some(p) = beside {
                        dirty |= p[word].load(Acquire);
                    }
                    if let Some(p) = opening {
                        dirty |= p[word].load(Acquire);
                    }
                    if let Some(p) = told {
                        dirty |= p[word].load(Acquire);
                    }
                    if dirty & mask != 0 {
                        return false;
                    }
                    b = until;
                }
            }
        }
        block = piece_end;
    }
    true
}

/// Whether nothing of `[start, end)` can have been written since an asking
/// noted it in the journal ([`PUBLISHED`]).
fn published(start: usize, end: usize) -> bool {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // (In this order: who puts something in beside a guard sets the one bit,
    // then clears the other, which an asking that is publishing the block may
    // just be setting.)
    light() && published_blocks(first, last)
}

/// Since the last frame line: what asking about title memory was. Kernel
/// askings and the KiB they walked; view ranges answered by their bits, by
/// the guards whole clean, and block by block; blocks made read-only; blocks
/// opened by ourselves; nanoseconds waiting for the guards' lock and
/// nanoseconds of changing protections (all threads); questions to Windows
/// about holes; kernel askings refused; nanoseconds in kernel askings; the
/// 4 KiB pages they found written.
#[cfg(feature = "diagnostics")]
static ASKS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];

#[cfg(feature = "diagnostics")]
fn tally(what: usize, n: u64) {
    ASKS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// [`ASKS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn asks() -> [u64; 13] {
    std::array::from_fn(|i| ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The guards' lock, the wait for it counted.
fn guards_timed() -> std::sync::MutexGuard<'static, Guards> {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let g = guards();
    #[cfg(feature = "diagnostics")]
    tally(7, started.elapsed().as_nanos() as u64);
    g
}

/// A set of blocks, a bit each: a fault, or a look at a range of thousands of
/// blocks, is a few words of it and no walk through a tree of every guarded
/// block there is.
struct Blocks(BTreeMap<usize, Box<[u64; Blocks::WORDS]>>);

impl Blocks {
    /// The words of 4 GiB.
    const WORDS: usize = 1 << 10;
    const IN_PIECE: usize = Blocks::WORDS * 64;

    const fn new() -> Blocks {
        Blocks(BTreeMap::new())
    }

    fn word(&self, word: usize) -> u64 {
        self.0.get(&(word / Blocks::WORDS)).map_or(0, |piece| piece[word % Blocks::WORDS])
    }

    fn contains(&self, block: usize) -> bool {
        self.word(block / 64) >> (block % 64) & 1 != 0
    }

    /// Whether it was not there.
    fn insert(&mut self, block: usize) -> bool {
        let piece = self.0.entry(block / Blocks::IN_PIECE).or_insert_with(|| Box::new([0; Blocks::WORDS]));
        let word = &mut piece[block % Blocks::IN_PIECE / 64];
        let was = *word;
        *word |= 1 << (block % 64);
        was != *word
    }

    /// Whether it was there.
    fn remove(&mut self, block: usize) -> bool {
        let Some(piece) = self.0.get_mut(&(block / Blocks::IN_PIECE)) else {
            return false;
        };
        let word = &mut piece[block % Blocks::IN_PIECE / 64];
        let was = *word;
        *word &= !(1 << (block % 64));
        was != *word
    }

    fn insert_all(&mut self, blocks: std::ops::Range<usize>) {
        for block in blocks {
            self.insert(block);
        }
    }

    /// Whether every block in `[first, last)` is in the set, checking 64 blocks
    /// per word (1 `BTreeMap` lookup per 4 GiB piece instead of bit-by-bit iteration).
    fn all_in(&self, first: usize, last: usize) -> bool {
        if first >= last {
            return true;
        }
        let mut word = first / 64;
        let last_word = last.div_ceil(64);
        while word < last_word {
            let piece_idx = word / Blocks::WORDS;
            let Some(piece) = self.0.get(&piece_idx) else {
                return false;
            };
            let piece_end = ((piece_idx + 1) * Blocks::WORDS).min(last_word);
            while word < piece_end {
                let mask = in_word(word * 64, first, last);
                if (piece[word % Blocks::WORDS] & mask) != mask {
                    return false;
                }
                word += 1;
            }
        }
        true
    }

    /// Those of `range`, in order.
    fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        // (Exclusive. No block's number is near the top.)
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        self.0.range(first / Blocks::IN_PIECE..=last / Blocks::IN_PIECE).flat_map(move |(&piece, words)| {
            let base = piece * Blocks::IN_PIECE;
            let from = first.max(base) - base;
            let to = last.min(base + Blocks::IN_PIECE).saturating_sub(base);
            let words = if from < to { &words[from / 64..to.div_ceil(64)] } else { &[][..] };
            words.iter().enumerate().flat_map(move |(k, &bits)| {
                let at = (from / 64 + k) * 64;
                BitsOf(bits & in_word(at, from, to)).map(move |bit| base + at + bit)
            })
        })
    }

    fn len(&self) -> usize {
        self.0.values().flat_map(|piece| piece.iter()).map(|word| word.count_ones() as usize).sum()
    }
}

/// Of the 64 blocks from `at` on, those in `[from, to)`, a bit each.
fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high { 0 } else { (u64::MAX >> (64 - (high - low))) << low }
}

/// The bits of a word that are set, by number.
struct BitsOf(u64);

impl Iterator for BitsOf {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let bit = (self.0 != 0).then(|| self.0.trailing_zeros() as usize)?;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

/// Whether a write fault opens the view that was written and leaves the
/// page's other views read-only, not clean any more
/// (`PORTSIDE_OPEN_ONE_VIEW=0`: opens them all, as before).
///
/// The others were opened (a change of protection each, under the guards'
/// lock, with other faults waiting) and made read-only again when the page
/// was next taken, though the title writes through one of them: 586 faults a
/// frame opened 880 blocks (run faults-1). A write through one left as it was
/// faults, and opens it.
fn open_one_view() -> bool {
    crate::toggled!("PORTSIDE_OPEN_ONE_VIEW")
}

/// How long a block the title has just opened by a write is left open by
/// those that take it (`PORTSIDE_GUARD_REST=<microseconds>`, 3,000 unless
/// given; `0`: not at all, as before).
///
/// 220 of a frame's 586 faults came within 3 ms after a refresh had taken the
/// block and made it read-only, while the title was still writing it, and
/// what a refresh takes is asked about again by the next within a millisecond
/// (run faults-1): made read-only, written, opened, up to a dozen times a
/// frame. A block that rests counts as written at each asking, so nothing is
/// missed; it is read-only at the first asking after its rest, which the
/// title's later writes are seen by.
fn rest() -> std::time::Duration {
    #[cfg(test)]
    {
        REST_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if !crate::toggled!("PORTSIDE_GUARD_REST") {
            return std::time::Duration::ZERO;
        }
        let us = *US.get_or_init(|| {
            std::env::var("PORTSIDE_GUARD_REST").ok().and_then(|v| v.trim().parse().ok()).filter(|us| *us > 1).unwrap_or(3000)
        });
        std::time::Duration::from_micros(us)
    }
}

#[cfg(test)]
thread_local! {
    /// [`rest`], for what this thread asks.
    static REST_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
    /// [`hot`], for this thread's faults.
    static HOT_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

/// Parses `PORTSIDE_GUARD_HOT` (milliseconds): defaults to `0.0` ms (off) when
/// unset or unparseable, `0.0` disables hot-block rest when `<= 0`, and
/// positive finite values override the duration (clamped to `1e6` ms).
fn parse_hot_ms(raw: Option<&str>) -> f64 {
    match raw.and_then(|v| v.trim().parse::<f64>().ok()).filter(|ms| ms.is_finite()) {
        Some(ms) if ms <= 0.0 => 0.0,
        Some(ms) => ms.min(1e6),
        None => 0.0,
    }
}

/// How long a block the title writes again and again is left open
/// (`PORTSIDE_GUARD_HOT=<milliseconds>`; off by default, `0` to disable, or
/// toggled by `PORTSIDE_AB`): a block that a write fault opens within that time
/// after its last rest ended rests that long.
///
/// Nearly every block a frame makes read-only is written again and faults:
/// 321 to 1,017 blocks made read-only and 323 to 331 guard faults a frame
/// in play (logs coolfox-20261126-155824 and -172435), each fault a change
/// of protection on a title thread and each guarding one on ours, with the
/// guards' lock held. A block that rests counts as written at every asking,
/// as for [`rest`], so nothing is missed: it is copied at each refresh that
/// takes it while it rests, with no fault and no change of protection.
fn hot() -> Option<std::time::Duration> {
    #[cfg(test)]
    {
        let keep = HOT_IN_TEST.get();
        (!keep.is_zero()).then_some(keep)
    }
    #[cfg(not(test))]
    {
        static HOT: std::sync::OnceLock<(std::time::Duration, Option<u32>)> = std::sync::OnceLock::new();
        let &(keep, _bit) = HOT.get_or_init(|| {
            let raw = std::env::var("PORTSIDE_GUARD_HOT").ok();
            let ms = parse_hot_ms(raw.as_deref());
            #[cfg(feature = "diagnostics")]
            let bit = crate::ab::bit("PORTSIDE_GUARD_HOT");
            #[cfg(not(feature = "diagnostics"))]
            let bit = None;
            (std::time::Duration::from_secs_f64(ms / 1000.0), bit)
        });
        #[cfg(feature = "diagnostics")]
        if _bit.is_some_and(|bit| !crate::ab::on(bit)) {
            return None;
        }
        (!keep.is_zero()).then_some(keep)
    }
}

struct Guards {
    /// Blocks we made read-only.
    protected: Blocks,
    /// Of those, the ones not written since a copy took them.
    clean: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: Blocks,
    /// Of those, the ones in placeholders ([`known_holes`]).
    held: Blocks,
    /// Blocks that were absent and turned out to be other memory than views
    /// when something was there again: never guarded, copied every time.
    foreign: BTreeSet<usize>,
    /// Blocks (first, past the last) the kernel writes now
    /// ([`kernel_writing`]), and blocks the runtime has unmapped in a change
    /// not yet done ([`title_memory_unmapping`]). Not in the sets above, and
    /// left as they are by [`guard`], which reports them written.
    kernel: Vec<(usize, usize)>,
    changing: Vec<(usize, usize)>,
    /// Blocks whose page is shown at other addresses too and that were made
    /// read-only together with those (which are in it as well): what opens
    /// one opens them all. (A write's range can be huge, `fread`'s, so only
    /// these are looked up.)
    aliased: Blocks,
    /// Blocks opened by a write fault, when ([`rest`]), and how long they
    /// rest for being written again and again ([`hot`]; zero if not).
    opened: std::collections::HashMap<usize, (std::time::Instant, std::time::Duration), std::hash::BuildHasherDefault<PageHash>>,
}

impl Guards {
    fn left_alone(&self, block: usize) -> bool {
        self.kernel.iter().chain(&self.changing).any(|&(first, last)| (first..last).contains(&block))
    }

    /// Whether `block` is left open for now: the title has just written it.
    fn rests(&self, block: usize, rest: std::time::Duration) -> bool {
        self.opened.get(&block).is_some_and(|&(at, hot)| at.elapsed() < rest.max(hot))
    }

    /// A write fault opened `block`.
    fn opened(&mut self, block: usize) {
        self.opened_at(block, std::time::Instant::now(), hot());
    }

    /// A write fault opened `block` at `at`; `hot`, as the faulting thread
    /// found [`hot`].
    fn opened_at(&mut self, block: usize, at: std::time::Instant, hot: Option<std::time::Duration>) {
        const MANY: usize = 1 << 13;
        if self.opened.len() >= MANY {
            self.opened.retain(|_, (at, hot)| at.elapsed() < (*hot).max(std::time::Duration::from_millis(50)));
            if self.opened.len() >= MANY {
                self.opened.clear();
            }
        }
        put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        // Opened again within that time after its last rest: it rests that
        // long now.
        let hot = hot
            .filter(|&keep| {
                self.opened.get(&block).is_some_and(|&(before, rested)| at.saturating_duration_since(before) < rested.max(rest()) + keep)
            })
            .unwrap_or_default();
        self.opened.insert(block, (at, hot));
    }

    /// `block`'s page is guarded together with its other views ([`ALIASED`]
    /// first).
    fn alias(&mut self, block: usize) {
        ALIASED.set(block);
        self.aliased.insert(block);
    }

    fn unalias(&mut self, block: usize) {
        if self.aliased.remove(block) {
            ALIASED.clear(block);
        }
    }
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: Blocks::new(),
    clean: Blocks::new(),
    absent: Blocks::new(),
    held: Blocks::new(),
    foreign: BTreeSet::new(),
    kernel: Vec::new(),
    changing: Vec::new(),
    aliased: Blocks::new(),
    opened: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
});

/// The guards' lock, with what faults opened without it settled first
/// ([`settle`]).
fn guards() -> std::sync::MutexGuard<'static, Guards> {
    let mut g = match GUARDS.try_lock() {
        Ok(g) => g,
        // (Held by this, whoever panicked with it: not to be asked for again.)
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => waited(3, || GUARDS.lock().unwrap_or_else(|e| e.into_inner())),
    };
    settle(&mut g);
    g
}

/// The 4 KiB pages of title memory that what shaders wrote was put into,
/// and the frame it last was: in pieces made when first needed and never let
/// go. Some 20,000 pages a frame are noted by the relay and the landing
/// threads: in a map behind one lock that was 309 waits for it and 280 looks
/// at its table in the 40 s of a profile, as many as all else of the landings'
/// notes (run faults-5).
struct Landed([std::sync::atomic::AtomicPtr<LandedPiece>; Landed::PIECES]);

/// Of 256 MiB: the frame (its low 31 bits and one), 0 for never.
type LandedPiece = [std::sync::atomic::AtomicU32; Landed::PAGES];

impl Landed {
    const PAGES: usize = 1 << 16;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 19;

    fn stamp(frame: u64) -> u32 {
        (frame as u32 & 0x7fff_ffff) + 1
    }

    fn note(&self, page: usize, frame: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return;
        };
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            let made: Box<LandedPiece> = Box::new([const { std::sync::atomic::AtomicU32::new(0) }; Landed::PAGES]);
            let made = Box::into_raw(made);
            piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                Ok(_) => made,
                Err(there) => {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(made) });
                    there
                }
            };
        }
        // SAFETY: a piece, which is never freed.
        let at = unsafe { &(&*piece)[page % Landed::PAGES] };
        let stamp = Landed::stamp(frame);
        // (Most are noted several times a frame: no write then.)
        if at.load(Relaxed) != stamp {
            at.store(stamp, Relaxed);
        }
    }

    /// Whether `page` was noted in a frame from `since` on, up to `now`.
    fn since(&self, page: usize, since: u64, now: u64) -> bool {
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return false;
        };
        // SAFETY: null, or a piece, which is never freed.
        let Some(piece) = (unsafe { place.load(std::sync::atomic::Ordering::Acquire).as_ref() }) else {
            return false;
        };
        let stamp = piece[page % Landed::PAGES].load(std::sync::atomic::Ordering::Relaxed);
        stamp != 0 && u64::from(Landed::stamp(now).wrapping_sub(stamp) & 0x7fff_ffff) <= now.saturating_sub(since)
    }
}

static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);

/// A page's number, spread.
#[derive(Default)]
struct PageHash(u64);

impl std::hash::Hasher for PageHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(26).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// What shaders wrote is about to go into title memory at `[at, at + len)`.
pub(crate) fn landing(at: usize, len: usize) {
    {
        let frame = crate::frame::current();
        let (first, last) = (at / KERNEL_PAGE, (at + len.max(1) - 1) / KERNEL_PAGE);
        (first..=last).for_each(|page| LANDED.note(page, frame));
        for (block, others) in elsewhere(at, len) {
            let block = block / KERNEL_PAGE;
            let here = first.max(block)..=last.min(block + BLOCK / KERNEL_PAGE - 1);
            for other in others {
                here.clone().for_each(|page| LANDED.note(page - block + other / KERNEL_PAGE, frame));
            }
        }
    }
    writing(at, len);
}

/// Notes shader writes landed directly into unguarded title memory
/// `[at, at + len)` whose modified 4 KiB pages are `pages`: records `LANDED`
/// (and any aliases) for [`landed_lately`] and notifies placed texture
/// descriptors ([`crate::descriptor::host::remapped`]) without taking `GUARDS`.
pub(crate) fn landed_unguarded(pages: &[usize], at: usize, len: usize) {
    if pages.is_empty() || len == 0 {
        return;
    }
    let frame = crate::frame::current();
    for &page in pages {
        LANDED.note(page, frame);
    }
    for (block, others) in elsewhere(at, len) {
        let first = block / KERNEL_PAGE;
        for &page in pages.iter().filter(|&&page| (first..first + BLOCK / KERNEL_PAGE).contains(&page)) {
            others.iter().for_each(|other| LANDED.note(page - first + other / KERNEL_PAGE, frame));
        }
        for other in others {
            crate::descriptor::host::remapped(other, BLOCK);
        }
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}


/// What shaders wrote went into title memory through another view of the
/// same pages (`crate::inplace::beside`): `pages` (of 4 KiB, by number)
/// hold some of it, all of them in `spans` (address, bytes).
///
/// Nothing faulted and no guard was opened. A guarded block stays read-only,
/// clean, and known by its bit ([`PUBLISHED`]), all of which say that the
/// title wrote nothing there: our write is an entry of the journal, which
/// every answer about the block comes from, the quick ones and the guards'
/// alike (a block whose guard is off they report anyway). So neither the
/// guards' lock nor a protection is touched here, or by the next refresh.
/// Noted after the bytes are in, never before: a copy that read the block
/// before they were did so with the number of an asking made before that,
/// which is under the one given here, and takes it again; noted before, a
/// copy could read the older bytes with a number above the note's.
///
/// Returns the note's number, and for each 64 KiB block noted the number of
/// the block's last write before (0: none is known).
pub(crate) fn landed_beside(pages: &[usize], spans: &[(usize, usize)]) -> (u64, Vec<(usize, u64)>) {
    let mut before = Vec::with_capacity(spans.len());
    let noted;
    // The same pages at other addresses: copies of the memory there have not
    // what was put in either.
    let elsewhere: Vec<(usize, Vec<usize>)> = spans.iter().flat_map(|&(at, len)| elsewhere(at, len)).collect();
    {
        let frame = crate::frame::current();
        for &page in pages {
            LANDED.note(page, frame);
        }
        for (block, others) in &elsewhere {
            let first = block / KERNEL_PAGE;
            for &page in pages.iter().filter(|&&page| (first..first + BLOCK / KERNEL_PAGE).contains(&page)) {
                others.iter().for_each(|other| LANDED.note(page - first + other / KERNEL_PAGE, frame));
            }
        }
    }
    {
        let mut j = journal_mut();
        let now = next_asking();
        noted = now;
        let mut blocks: Vec<(usize, u16)> = Vec::with_capacity(spans.len());
        for &page in pages {
            let (block, part) = (page / PARTS, 1u16 << (page % PARTS));
            match blocks.last_mut() {
                Some((last, parts)) if *last == block => *parts |= part,
                _ => blocks.push((block, part)),
            }
        }
        let mut any_dirty = !blocks.is_empty();
        for (block, parts) in blocks {
            before.push((block, j.note(block, parts, now)));
        }
        for (_, others) in &elsewhere {
            for other in others {
                j.note(other / PAGE, WHOLE, now);
                any_dirty = true;
            }
        }
        if any_dirty {
            bump_journal_watermark();
        }
    }
    for &(at, len) in spans {
        // A placed texture there changes with no descriptor written.
        crate::descriptor::host::remapped(at, len);
    }
    for other in elsewhere.into_iter().flat_map(|(_, others)| others) {
        crate::descriptor::host::remapped(other, BLOCK);
    }
    (noted, before)
}

/// Whether every write of the title's to 64 KiB block `block` so far is in
/// the journal ([`PUBLISHED`]).
pub(crate) fn block_published(block: usize) -> bool {
    published(block * BLOCK, (block + 1) * BLOCK)
}

/// Whether shaders' writes went into a page of `[at, at + len)` in the last
/// `frames` frames.
pub(crate) fn landed_lately(at: usize, len: usize, frames: u64) -> bool {
    let now = crate::frame::current();
    (at / 4096..=(at + len.max(1) - 1) / 4096).any(|page| LANDED.since(page, now.saturating_sub(frames), now))
}

/// Whether every block of `[at, at + len)` is view memory written since a
/// host copy last took it: guarded then, and the guard is off. (Written by
/// the title, or by us putting a flight's shader writes into it, if not
/// beside the guard, [`landed_beside`].) Not for
/// blocks no copy ever took, which were never guarded: the caller's range
/// lies in a copy a flight was given, which took all of it. (Nor for blocks
/// read-only by way of another view of their page: whether they were written
/// since is not known.)
pub(crate) fn written_since_taken(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let g = guards();
    (at / BLOCK..=(at + len - 1) / BLOCK)
        .all(|b| !g.clean.contains(b) && !g.absent.contains(b) && !g.protected.contains(b))
}

/// `PORTSIDE_GUARD_ASK=1` asks Windows (`is_view`) on every guard check.
fn guard_ask_every() -> bool {
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASK.get_or_init(|| std::env::var_os("PORTSIDE_GUARD_ASK").is_some_and(|v| v == "1"))
}

/// Protects and re-covers every block in sorted `written`, coalescing
/// contiguous open runs for [`protect_with`] and contiguous already-protected
/// runs for [`cover_with`], and returns the subset that ended clean or held
/// and should be published once noted in [`JOURNAL`]. Drops `g` before returning.
fn guard_written_blocks(
    mut g: std::sync::MutexGuard<'static, Guards>,
    written: &[usize],
    light_on: bool,
    rest: std::time::Duration,
    unlocked_faults: bool,
) -> Vec<usize> {
    let mut publishable: Vec<usize> = Vec::new();
    let flush_run = |g: &mut Guards, from: usize, to: usize, publishable: &mut Vec<usize>| {
        protect_with(g, from, to, rest);
        if light_on {
            for b in from..to {
                if (g.clean.contains(b) || g.held.contains(b)) && !unsettled(b, b + 1) {
                    publishable.push(b);
                }
            }
        }
    };
    let flush_cover = |g: &mut Guards, from: usize, to: usize, publishable: &mut Vec<usize>| {
        g.clean.insert_all(from..to);
        cover_with(g, from, to, rest);
        if light_on {
            for b in from..to {
                if g.clean.contains(b) && !unsettled(b, b + 1) {
                    publishable.push(b);
                }
            }
        }
    };
    let mut run: Option<(usize, usize)> = None;
    let mut cover_run: Option<(usize, usize)> = None;
    for &block in written {
        if let Some((from, to)) = run
            && to != block
        {
            flush_run(&mut g, from, to, &mut publishable);
            run = None;
            // When faults take `GUARDS`, briefly yield the lock between disjoint
            // runs so waiting title write faults don't starve; with
            // `PORTSIDE_FAULT_UNLOCKED=1`, faults do not wait on `GUARDS`.
            if !unlocked_faults {
                drop(g);
                g = guards_timed();
            }
        } else if let Some((from, to)) = cover_run
            && to != block
        {
            flush_cover(&mut g, from, to, &mut publishable);
            cover_run = None;
            if !unlocked_faults {
                drop(g);
                g = guards_timed();
            }
        }
        // Opened by a fault that took no lock, or another view of such a
        // block's page, and not settled yet: told as written, and left as it
        // is (`OPENING`).
        if unsettled(block, block + 1) {
            if let Some((from, to)) = run.take() {
                flush_run(&mut g, from, to, &mut publishable);
            }
            if let Some((from, to)) = cover_run.take() {
                flush_cover(&mut g, from, to, &mut publishable);
            }
            continue;
        }
        // Told as written by this, and read by the caller after.
        if BESIDE.take(block) {
            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        }
        if g.protected.contains(block) {
            // Read-only by way of another view of its page, or not clean
            // because one could not be made so. (Or clean, and bytes were put
            // in beside the guard: it stays.)
            if let Some((from, to)) = run.take() {
                flush_run(&mut g, from, to, &mut publishable);
            }
            if g.clean.contains(block) {
                if let Some((from, to)) = cover_run.take() {
                    flush_cover(&mut g, from, to, &mut publishable);
                }
                if light_on && !unsettled(block, block + 1) {
                    publishable.push(block);
                }
                continue;
            }
            cover_run = Some((cover_run.map_or(block, |r| r.0), block + 1));
        } else if !g.foreign.contains(&block) && !g.left_alone(block) && !g.rests(block, rest) {
            if let Some((from, to)) = cover_run.take() {
                flush_cover(&mut g, from, to, &mut publishable);
            }
            run = Some((run.map_or(block, |r| r.0), block + 1));
        } else {
            if let Some((from, to)) = run.take() {
                flush_run(&mut g, from, to, &mut publishable);
            }
            if let Some((from, to)) = cover_run.take() {
                flush_cover(&mut g, from, to, &mut publishable);
            }
        }
    }
    if let Some((from, to)) = run {
        flush_run(&mut g, from, to, &mut publishable);
    }
    if let Some((from, to)) = cover_run {
        flush_cover(&mut g, from, to, &mut publishable);
    }
    drop(g);
    publishable
}

/// Batched submission-level variant of [`guard_inner`] hoisted into [`ask_once`]:
/// scans all dirty `MEM_MAPPED` view spans under a single `GUARDS` acquisition
/// (releasing only if unknown spans or non-held holes need `VirtualQuery`),
/// coalescing contiguous open runs across all spans before parallel workers
/// launch. Returns `(verified_view_spans, written_blocks, publishable_blocks)`.
fn guard_many_with(
    view_pieces: &[(usize, usize)],
    rest: std::time::Duration,
    unlocked_faults: bool,
) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
    #[cfg(feature = "diagnostics")]
    let guarding = std::time::Instant::now();
    let light_on = light();
    let ask_every = guard_ask_every();
    let mut active: Vec<(usize, usize)> = Vec::with_capacity(view_pieces.len());
    for &(first, last) in view_pieces {
        if first >= last {
            continue;
        }
        if light_on && published_blocks(first, last) {
            #[cfg(feature = "diagnostics")]
            tally(3, 1);
            continue;
        }
        active.push((first, last));
    }
    if active.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    if !INSTALLED.load(std::sync::atomic::Ordering::Acquire) {
        install();
    }
    let mut g = guards_timed();
    let mut unknown: Vec<(usize, usize)> = Vec::new();
    let mut known: Vec<(usize, usize)> = Vec::with_capacity(active.len());
    for (first, last) in active {
        if !ask_every && (PROTECTED.any(first, first + 1) || g.protected.contains(first) || g.absent.contains(first)) {
            known.push((first, last));
        } else {
            unknown.push((first, last));
        }
    }
    if !unknown.is_empty() {
        drop(g);
        let mut verified = Vec::new();
        for (first, last) in unknown {
            if is_view(first * BLOCK, last * BLOCK) {
                verified.push((first, last));
            }
        }
        if !verified.is_empty() {
            known.extend(verified);
            known.sort_unstable();
        }
        if known.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        g = guards_timed();
    }
    let mut view_asked: Vec<(usize, usize)> = Vec::with_capacity(known.len());
    let mut dirty_spans: Vec<(usize, usize)> = Vec::new();
    for (first, last) in known {
        view_asked.push((first, last));
        if g.clean.all_in(first, last) && !BESIDE.any(first, last) && !unsettled(first, last) {
            #[cfg(feature = "diagnostics")]
            tally(3, 1);
        } else {
            dirty_spans.push((first, last));
        }
    }
    if dirty_spans.is_empty() {
        drop(g);
        return (view_asked, Vec::new(), Vec::new());
    }
    let mut unsure: Vec<usize> = Vec::new();
    for &(first, last) in &dirty_spans {
        for word in first / 64..last.div_ceil(64) {
            let bits = g.absent.word(word) & !g.held.word(word) & in_word(word * 64, first, last);
            if bits != 0 {
                unsure.extend(BitsOf(bits).map(|bit| word * 64 + bit));
            }
        }
    }
    if !unsure.is_empty() {
        drop(g);
        let mut came: Vec<(usize, bool)> = Vec::new();
        let mut uncommitted_until = 0usize;
        for block in unsure {
            if block >= uncommitted_until {
                uncommitted_until = uncommitted_end(block);
                #[cfg(feature = "diagnostics")]
                tally(9, 1);
            }
            if block >= uncommitted_until {
                came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
            }
        }
        g = guards_timed();
        for &(block, view) in &came {
            if g.absent.remove(block) && !view {
                g.foreign.insert(block);
            }
        }
    }
    let mut written: Vec<usize> = Vec::new();
    for &(first, last) in &dirty_spans {
        #[cfg(feature = "diagnostics")]
        tally(4, 1);
        for word in first / 64..last.div_ceil(64) {
            let known_bits = (g.clean.word(word) & !BESIDE.word(word) | g.absent.word(word))
                & !OPENING.word(word)
                & !TOLD.word(word);
            written.extend(BitsOf(!known_bits & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
        }
    }
    let publishable = guard_written_blocks(g, &written, light_on, rest, unlocked_faults);
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        let us = guarding.elapsed().as_micros() as u64;
        add(C::GuardUs, us);
        add(C::Watches, dirty_spans.len() as u64);
        add(C::WatchUs, us);
        slow(us);
        for &(first, last) in &dirty_spans {
            crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
        }
    }
    (view_asked, written, publishable)
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them, along with the subset that ended clean/held
/// and should be marked in [`PUBLISHED`] once noted in [`JOURNAL`].
/// `None` if the memory is not a view.
fn guard_inner(start: usize, end: usize) -> Option<(Vec<usize>, Vec<usize>)> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `PORTSIDE_GUARD_ASK=1` asks every time, as before.
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return Some((Vec::new(), Vec::new()));
    }
    let light_on = light();
    // Lock-free clean fast path: if every block is already published, clean,
    // not written beside a guard, and not being opened unlocked, nothing changed.
    if light_on && published_blocks(first, last) {
        #[cfg(feature = "diagnostics")]
        tally(3, 1);
        return Some((Vec::new(), Vec::new()));
    }
    let ask_every = guard_ask_every();
    let known_fast = !ask_every && PROTECTED.any(first, first + 1);
    if known_fast {
        install();
    }
    let rest = rest();
    // Single `GUARDS` acquisition covers `known`, word-level `all_in` clean check,
    // `unsure` hole collection, and protecting `written` whenever `known && unsure.is_empty()`.
    let mut g = guards_timed();
    let known = known_fast || (!ask_every && (g.protected.contains(first) || g.absent.contains(first)));
    if !known {
        drop(g);
        if !is_view(start, end) {
            return None;
        }
        install();
        g = guards_timed();
    } else if !INSTALLED.load(std::sync::atomic::Ordering::Acquire) {
        drop(g);
        install();
        g = guards_timed();
    }
    if g.clean.all_in(first, last) && !BESIDE.any(first, last) && !unsettled(first, last) {
        // Nothing written, mapped or new since the range was last taken.
        #[cfg(feature = "diagnostics")]
        tally(3, 1);
        return Some((Vec::new(), Vec::new()));
    }
    // The holes that an ordinary commit may have filled, with no word of the
    // runtime's. Checked word-by-word; only if any non-held absent block exists
    // do we release `GUARDS` to query Windows.
    let mut unsure: Vec<usize> = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        let bits = g.absent.word(word) & !g.held.word(word) & in_word(word * 64, first, last);
        if bits != 0 {
            unsure.extend(BitsOf(bits).map(|bit| word * 64 + bit));
        }
    }
    if !unsure.is_empty() {
        drop(g);
        let mut came: Vec<(usize, bool)> = Vec::new();
        let mut uncommitted_until = first;
        for block in unsure {
            // One question for the blocks of a region.
            if block >= uncommitted_until {
                uncommitted_until = uncommitted_end(block);
                #[cfg(feature = "diagnostics")]
                tally(9, 1);
            }
            if block >= uncommitted_until {
                // The hole may have been given up, and its address be the
                // title's heap's, or code's, now: not ours to guard.
                came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
            }
        }
        g = guards_timed();
        for &(block, view) in &came {
            if g.absent.remove(block) && !view {
                g.foreign.insert(block);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    tally(4, 1);
    // The range's blocks that are neither clean nor known to be holes. A
    // frame asks about some 10 GB of view memory, 150,000 blocks, nearly all
    // clean.
    let mut written = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        let known = (g.clean.word(word) & !BESIDE.word(word) | g.absent.word(word)) & !OPENING.word(word) & !TOLD.word(word);
        written.extend(BitsOf(!known & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
    }
    let publishable = guard_written_blocks(g, &written, light_on, rest, unlocked());
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
    Some((written, publishable))
}

#[cfg(test)]
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    guard_inner(start, end).map(|(written, _)| written)
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `PORTSIDE_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("PORTSIDE_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Sorts, deduplicates, and coalesces block indices into contiguous half-open
/// runs `[from, to)` so `VirtualProtect` covers each contiguous span in one
/// syscall instead of one per 64 KiB block.
fn coalesce_block_runs(mut blocks: Vec<usize>) -> Vec<(usize, usize)> {
    if blocks.is_empty() {
        return Vec::new();
    }
    blocks.sort_unstable();
    blocks.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for b in blocks {
        match runs.last_mut() {
            Some((_, end)) if *end == b => *end = b + 1,
            _ => runs.push((b, b + 1)),
        }
    }
    runs
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// coalescing contiguous committed views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `PORTSIDE_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect_with(g: &mut Guards, from: usize, to: usize, rest: std::time::Duration) {
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
    protect_here(g, from, to);
    cover_with(g, from, to, rest);
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`PORTSIDE_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the blocks `[from, to)`, which are read-only by our hand where they
/// can be: every other view of their pages is made read-only too (coalescing
/// contiguous alias blocks into batched `VirtualProtect` runs). Where one
/// cannot be (the kernel writes through it now, or the runtime is changing
/// it), a write through it would not be seen: that block is not clean, and
/// told as written at every asking, until it can. Whether all are covered.
fn cover_with(g: &mut Guards, from: usize, to: usize, rest: std::time::Duration) -> bool {
    let pairs = elsewhere(from * BLOCK, (to - from) * BLOCK);
    if pairs.is_empty() {
        return true;
    }
    if pairs.len() == 1 {
        let mut all = true;
        for (page, others) in pairs {
            let block = page / BLOCK;
            if !g.protected.contains(block) {
                continue;
            }
            #[cfg(feature = "diagnostics")]
            ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            g.alias(block);
            let mut covered = true;
            for other in others {
                covered &= protect_alias_with(g, other / BLOCK, rest);
            }
            if !covered {
                all = false;
                g.clean.remove(block);
            }
        }
        return all;
    }
    let mut active: Vec<(usize, Vec<usize>)> = Vec::with_capacity(pairs.len());
    let mut to_protect: Vec<usize> = Vec::new();
    for (page, others) in pairs {
        let block = page / BLOCK;
        if !g.protected.contains(block) {
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.alias(block);
        for &other in &others {
            let ob = other / BLOCK;
            g.alias(ob);
            if OPENING.any(ob, ob + 1) || g.protected.contains(ob) || g.left_alone(ob) {
                continue;
            }
            if soft_block(ob) {
                PROTECTED.set(ob);
                g.protected.insert(ob);
                SOFT_GUARDS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                continue;
            }
            if !g.rests(ob, rest) {
                to_protect.push(ob);
            }
        }
        active.push((block, others));
    }
    if !to_protect.is_empty() {
        protect_alias_runs(g, to_protect);
    }
    let mut all = true;
    for (block, others) in active {
        let covered = others.iter().all(|&other| {
            let ob = other / BLOCK;
            !OPENING.any(ob, ob + 1) && g.protected.contains(ob)
        });
        if !covered {
            all = false;
            g.clean.remove(block);
        }
    }
    all
}

/// Applies `PAGE_READONLY` to a single alias block whose `PROTECTED` bit is
/// already set, recording it in `g.protected` on success or clearing
/// `PROTECTED` on failure.
fn protect_alias_block(g: &mut Guards, block: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    #[cfg(feature = "diagnostics")]
    {
        tally(5, 1);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        g.protected.insert(block);
        #[cfg(feature = "diagnostics")]
        crate::faultbook::note(crate::faultbook::What::Alias, block, 0, 0);
        return true;
    }
    if done {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
    }
    PROTECTED.clear(block);
    false
}

/// Coalesces `blocks` into contiguous runs and protects each run with one
/// `VirtualProtect` syscall (falling back per block only if a run crosses
/// mappings or hits an uncommitted hole).
fn protect_alias_runs(g: &mut Guards, blocks: Vec<usize>) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    for (run_from, run_to) in coalesce_block_runs(blocks) {
        // Ahead of the protection (`PROTECTED`).
        (run_from..run_to).for_each(|b| PROTECTED.set(b));
        if run_to - run_from == 1 {
            protect_alias_block(g, run_from);
            continue;
        }
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: title view memory; only its protection changes.
        let done = unsafe {
            VirtualProtect(
                (run_from * BLOCK) as *const _,
                (run_to - run_from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        #[cfg(feature = "diagnostics")]
        {
            tally(5, (run_to - run_from) as u64);
            tally(8, started.elapsed().as_nanos() as u64);
        }
        if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            g.protected.insert_all(run_from..run_to);
            #[cfg(feature = "diagnostics")]
            for b in run_from..run_to {
                crate::faultbook::note(crate::faultbook::What::Alias, b, 0, 0);
            }
            continue;
        }
        if done {
            // Not for us to guard: restore previous protection and clear `PROTECTED`.
            // SAFETY: as above.
            unsafe {
                VirtualProtect(
                    (run_from * BLOCK) as *const _,
                    (run_to - run_from) * BLOCK,
                    old,
                    &mut old,
                );
            }
            PROTECTED.clear_all(run_from, run_to);
            continue;
        }
        for b in run_from..run_to {
            protect_alias_block(g, b);
        }
    }
}

/// Makes `block` read-only: another view of a page a copy is about to take
/// through its own, so that a write through this one faults too. It is not
/// noted clean: the copies of title memory at this view have not taken the
/// page ([`guard`] tells such a block as written, then notes it clean).
/// One that is clean stays so: had the page been written since its copies
/// took it, [`open`] would have opened it. Whether it is read-only now.
fn protect_alias_with(g: &mut Guards, block: usize, rest: std::time::Duration) -> bool {
    g.alias(block);
    // (After its `ALIASED` bit: a fault that did not see that one is seen
    // here.) Being opened: writable, whatever the notes say.
    if OPENING.any(block, block + 1) {
        return false;
    }
    if g.protected.contains(block) {
        return true;
    }
    if g.left_alone(block) {
        return false;
    }
    // A view in the runtime's books alone ([`use_soft_views`]): nothing
    // writes through it before a fault makes it a mapping of the host's,
    // which opens it and every other view of its page
    // ([`title_memory_made_real`]). Guarded in the books, with no call to
    // the host, which has a placeholder there and would refuse: then the
    // view guarded with it was never clean and copied again at every asking
    // (run xw-lazy, `PORTSIDE_LAZY_VIEWS=1`: 2.4 to 3.4 GB of copies a frame,
    // 2 fps).
    if soft_block(block) {
        PROTECTED.set(block);
        g.protected.insert(block);
        SOFT_GUARDS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    if g.rests(block, rest) {
        return false;
    }
    // Ahead of the protection.
    PROTECTED.set(block);
    protect_alias_block(g, block)
}

#[cfg(test)]
fn protect_alias(g: &mut Guards, block: usize) -> bool {
    protect_alias_with(g, block, rest())
}

/// [`protect_with`] for one range, without the other views of its pages.
fn protect_here(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE,
        VirtualProtect, VirtualQuery,
    };
    if from >= to {
        return;
    }
    let set = |from: usize, to: usize| {
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: title view memory; only its protection changes.
        let mut done = unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        if done && !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            // What is there is not for us to guard (code, or memory the
            // title protects itself): as it was.
            // SAFETY: as above.
            unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
            done = false;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(5, (to - from) as u64);
            tally(8, started.elapsed().as_nanos() as u64);
        }
        done
    };
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.insert_all(from..to);
        g.clean.insert_all(from..to);
    };
    // Ahead of the protection (`PROTECTED`).
    (from..to).for_each(|block| PROTECTED.set(block));
    // Views in the runtime's books alone ([`use_soft_views`]) are guarded
    // there: the host has a placeholder at their addresses, would refuse,
    // and the block would count as not there. Nothing writes through one
    // before a fault makes it real, which opens it
    // ([`title_memory_made_real`]).
    let soft = soft_runs(from * BLOCK, (to - from) * BLOCK);
    let in_books = |block: usize| soft.iter().any(|&(at, n)| at <= block * BLOCK && (block + 1) * BLOCK <= at + n);
    let holes_known = known_holes();
    if soft.is_empty() {
        if set(from, to) {
            note(g, from, to);
            return;
        }
        if to - from == 1 {
            PROTECTED.clear(from);
            let uncommitted_until = uncommitted_end(from);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
            if from < uncommitted_until {
                g.absent.insert(from);
                if holes_known && placeholder(from) {
                    g.held.insert(from);
                }
            }
            return;
        }
    }
    // Whole-range `VirtualProtect` failed (spans multiple mappings, holes, or
    // soft views): step by contiguous `VirtualQuery` VM regions so each
    // contiguous committed mapping takes ONE `VirtualProtect` syscall and each
    // contiguous uncommitted hole takes ONE query instead of one per block.
    let mut block = from;
    let mut uncommitted_until = from;
    let mut uncommitted_held = false;
    while block < to {
        if in_books(block) {
            note(g, block, block + 1);
            SOFT_GUARDS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            block += 1;
            continue;
        }
        if block < uncommitted_until {
            let mut hole_end = uncommitted_until.min(to);
            if !soft.is_empty() {
                let mut end = block + 1;
                while end < hole_end && !in_books(end) {
                    end += 1;
                }
                hole_end = end;
            }
            PROTECTED.clear_all(block, hole_end);
            g.absent.insert_all(block..hole_end);
            if uncommitted_held {
                g.held.insert_all(block..hole_end);
            }
            block = hole_end;
            continue;
        }
        let soft_stop = if soft.is_empty() {
            to
        } else {
            let mut end = block + 1;
            while end < to && !in_books(end) {
                end += 1;
            }
            end
        };
        if soft_stop - block == 1 {
            if set(block, block + 1) {
                note(g, block, block + 1);
            } else {
                PROTECTED.clear(block);
                uncommitted_until = uncommitted_end(block);
                #[cfg(feature = "diagnostics")]
                tally(9, 1);
                uncommitted_held = block < uncommitted_until && holes_known && placeholder(block);
                if block < uncommitted_until {
                    g.absent.insert(block);
                    if uncommitted_held {
                        g.held.insert(block);
                    }
                }
            }
            block += 1;
            continue;
        }
        // SAFETY: plain data filled in by `VirtualQuery`.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: valid out pointer of the right size.
        let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            PROTECTED.clear(block);
            block += 1;
            continue;
        }
        let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK;
        if matches!(info.State, MEM_RESERVE | MEM_FREE) {
            uncommitted_until = region_end;
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
            if block < uncommitted_until {
                uncommitted_held = holes_known && placeholder(block);
                let hole_end = uncommitted_until.min(soft_stop);
                PROTECTED.clear_all(block, hole_end);
                g.absent.insert_all(block..hole_end);
                if uncommitted_held {
                    g.held.insert_all(block..hole_end);
                }
                block = hole_end;
            } else {
                // Partly committed block: leading page(s) reserved, later pages committed.
                PROTECTED.clear(block);
                block += 1;
            }
        } else if info.State == MEM_COMMIT && matches!(info.Protect, PAGE_READWRITE | PAGE_READONLY) {
            let commit_end = region_end.min(soft_stop);
            if commit_end > block && set(block, commit_end) {
                note(g, block, commit_end);
                block = commit_end;
            } else if set(block, block + 1) {
                note(g, block, block + 1);
                block += 1;
            } else {
                PROTECTED.clear(block);
                uncommitted_until = uncommitted_end(block);
                #[cfg(feature = "diagnostics")]
                tally(9, 1);
                uncommitted_held = block < uncommitted_until && holes_known && placeholder(block);
                if block < uncommitted_until {
                    g.absent.insert(block);
                    if uncommitted_held {
                        g.held.insert(block);
                    }
                }
                block += 1;
            }
        } else {
            // Committed with non-guardable protection (e.g. executable code or
            // `PAGE_NOACCESS`): leave protection untouched and do not mark absent.
            let skip_end = region_end.min(soft_stop).max(block + 1);
            PROTECTED.clear_all(block, skip_end);
            block = skip_end;
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; how many there were. The same physical pages at
/// every other view of them are written by that too (the write that faulted,
/// or is ours, `crate::host::copy_mapped`, goes through one view): they are
/// clean no longer, whether they are opened as well ([`open_one_view`]) or
/// not.
fn open(g: &mut Guards, start: usize, end: usize) -> usize {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return 0;
    }
    let mut blocks: Vec<usize> = g.protected.range(first..last).collect();
    let here = blocks.len();
    let aliased: Vec<usize> = g.aliased.range(first..last).collect();
    if !aliased.is_empty() {
        let one = open_one_view();
        for block in aliased {
            g.unalias(block);
            for other in crate::inplace::pages_of(block * BLOCK) {
                let other = other / BLOCK;
                if one {
                    // Before the first can be written.
                    g.clean.remove(other);
                    PUBLISHED.clear(other);
                    continue;
                }
                g.unalias(other);
                if !(first..last).contains(&other) && g.protected.contains(other) {
                    blocks.push(other);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add((blocks.len() - here) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    unguard(g, &blocks);
    here
}

/// Gives write access back to `blocks`, guarded ones, coalescing contiguous
/// runs into batched `VirtualProtect` syscalls.
fn unguard(g: &mut Guards, blocks: &[usize]) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    if blocks.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // All of them before the first can be written: a write through one is a
    // write of the others' bytes.
    for &block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
    }
    let unguard_one = |block: usize| {
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe {
            if VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) != 0
                && !matches!(old, PAGE_READONLY | PAGE_READWRITE)
            {
                // Not what we left there: the address is other memory's
                // (code's, say), which keeps its protection.
                VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old);
            }
        }
        PROTECTED.clear(block);
    };
    let unguard_run = |run_from: usize, run_to: usize| {
        if run_to - run_from == 1 {
            unguard_one(run_from);
            return;
        }
        let mut old = 0;
        // SAFETY: contiguous blocks we made read-only.
        let done = unsafe {
            VirtualProtect(
                (run_from * BLOCK) as *const _,
                (run_to - run_from) * BLOCK,
                PAGE_READWRITE,
                &mut old,
            ) != 0
        };
        if done && matches!(old, PAGE_READONLY | PAGE_READWRITE) {
            PROTECTED.clear_all(run_from, run_to);
        } else if done {
            // SAFETY: restoring unexpected protection on the run.
            unsafe {
                VirtualProtect(
                    (run_from * BLOCK) as *const _,
                    (run_to - run_from) * BLOCK,
                    old,
                    &mut old,
                );
            }
            PROTECTED.clear_all(run_from, run_to);
        } else {
            for block in run_from..run_to {
                unguard_one(block);
            }
        }
    };
    if blocks.len() == 1 {
        unguard_one(blocks[0]);
    } else if blocks.is_sorted_by(|a, b| a < b) {
        // Common zero-allocation path: `blocks` is already strictly ascending.
        let mut run_from = blocks[0];
        let mut run_to = run_from + 1;
        for &b in &blocks[1..] {
            if b == run_to {
                run_to = b + 1;
            } else {
                unguard_run(run_from, run_to);
                run_from = b;
                run_to = b + 1;
            }
        }
        unguard_run(run_from, run_to);
    } else {
        for (run_from, run_to) in coalesce_block_runs(blocks.to_vec()) {
            unguard_run(run_from, run_to);
        }
    }
    #[cfg(feature = "diagnostics")]
    tally(8, started.elapsed().as_nanos() as u64);
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    let last = at.saturating_add(len).div_ceil(BLOCK);
    if !light() || PROTECTED.any(at / BLOCK, last) {
        let mut g = guards_timed();
        let opened = open(&mut g, at, at.saturating_add(len));
        #[cfg(feature = "diagnostics")]
        {
            tally(6, opened as u64);
            crate::faultbook::note(crate::faultbook::What::Ours, at / BLOCK, last, opened as u64);
        }
        let _ = opened;
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// The kernel writes title memory `[at, at + len)` until what this returns
/// is dropped ([`kernel_writing`]).
pub struct KernelWrite(usize, usize);

/// The runtime is about to have the kernel write title memory
/// `[at, at + len)` (a file read): its guarded blocks are opened, as by
/// [`writing`], and no refresh guards them again before what this returns is
/// dropped, at the end of that call. One that did would make the kernel's
/// write fail (the kernel does not fault into our handler): a read cut
/// short, which the title takes for what the file holds.
pub fn kernel_writing(at: usize, len: usize) -> KernelWrite {
    // The kernel's write does not fault into the handler.
    materialize(at, len);
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    {
        let mut g = guards_timed();
        open(&mut g, at, at.saturating_add(len));
        if len != 0 {
            // Nothing known of them stands while they are left alone.
            let absent: Vec<usize> = g.absent.range(first..last).collect();
            for block in absent {
                g.absent.remove(block);
                if g.held.remove(block) {
                    PUBLISHED.clear(block);
                }
            }
            g.kernel.push((first, last));
        }
    }
    crate::descriptor::host::remapped(at, len);
    KernelWrite(first, if len == 0 { first } else { last })
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if self.0 == self.1 {
            return;
        }
        let mut g = guards();
        if let Some(i) = g.kernel.iter().position(|&r| r == (self.0, self.1)) {
            g.kernel.swap_remove(i);
        }
    }
}

/// What `PORTSIDE_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("PORTSIDE_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    {
        let mut g = guards();
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&mut g, at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again - and are, the pages noted written, which also has the next check
/// guard the new view ([`cover`]).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    // (A block is noted in `PROTECTED` ahead of the look at its page's views
    // that did not find this one yet.)
    if !ranges.iter().any(|&(at, n)| PROTECTED.any(at / BLOCK, (at + n).div_ceil(BLOCK))) {
        return;
    }
    // All of them, once one is guarded: another may have been made clean
    // since that look, relying on those that are opened here. And all
    // together: none may be writable while another is clean (who asks about
    // that one by its bits takes no lock).
    let mut g = guards();
    let blocks: Vec<usize> =
        ranges.iter().flat_map(|&(at, n)| g.protected.range(at / BLOCK..(at + n).div_ceil(BLOCK)).collect::<Vec<_>>()).collect();
    #[cfg(feature = "diagnostics")]
    ALIASES[2].fetch_add(blocks.len() as u64, std::sync::atomic::Ordering::Relaxed);
    unguard(&mut g, &blocks);
}

/// The runtime is about to unmap a view of which it maps a part again at
/// once ([`title_memory_unmapping`] of all of it comes next): the title's
/// threads may write through that part before we are told of it
/// ([`views_mapped`]). What is guarded of its pages at other views is opened,
/// and not guarded again before the change is done ([`Remapping`]).
pub fn title_memory_splitting(at: usize, len: usize) {
    forget_reservations(at, len);
    let others: Vec<usize> = elsewhere(at, len).into_iter().flat_map(|(_, others)| others).collect();
    if others.is_empty() {
        return;
    }
    let mut g = guards();
    // (The view itself too: the part that stays is read-only until then. And
    // all of them told as written before the first is writable.)
    for &other in &others {
        g.clean.remove(other / BLOCK);
        PUBLISHED.clear(other / BLOCK);
    }
    open(&mut g, at, at.saturating_add(len));
    for other in others {
        open(&mut g, other, other + BLOCK);
        if CHANGING.get().0 {
            CHANGING.set((true, true));
            g.changing.push((other / BLOCK, other / BLOCK + 1));
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>);

impl Drop for Remapping {
    fn drop(&mut self) {
        // The change is done: what is there now may be guarded.
        if CHANGING.replace((false, false)).1 {
            guards().changing.clear();
        }
        CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// How often the runtime began or ended a change of what title memory
/// shows: odd while one is under way.
static CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// This thread holds [`Remapping`]; and put blocks in
    /// [`Guards::changing`].
    static CHANGING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// For [`again_after_change`]: to be asked before what may fail.
pub(crate) fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::SeqCst)
}

/// `f` failed to read or write title memory, at some time since [`changes`]
/// said `since`. If the runtime changed a mapping in that time, the pages
/// may have been away for that moment only ([`MAPPING`]): again, when the
/// change is done. Whether `f` did it.
pub(crate) fn again_after_change(since: u64, mut f: impl FnMut() -> bool) -> bool {
    let mut since = since;
    for _ in 0..4 {
        let now = change_done();
        if now == since {
            return false;
        }
        since = now;
        if f() {
            return true;
        }
    }
    false
}

/// Returns when the change of a mapping that is under way, if one is, is
/// over (or has been going on for 2 ms): pages it took away for its moment
/// are back. Another may have begun.
pub(crate) fn change_over() {
    let now = changes();
    if now.is_multiple_of(2) {
        return;
    }
    let started = std::time::Instant::now();
    while changes() == now && started.elapsed().as_millis() < 2 {
        for _ in 0..50 {
            std::hint::spin_loop();
        }
    }
}

/// [`changes`], when no change is under way (or one has been for a second).
fn change_done() -> u64 {
    let mut tries = 0;
    let mut started = None;
    loop {
        let now = changes();
        if now.is_multiple_of(2) {
            return now;
        }
        tries += 1;
        if tries < 100 {
            std::hint::spin_loop();
            continue;
        }
        if started.get_or_insert_with(std::time::Instant::now).elapsed().as_secs() >= 1 {
            return now;
        }
        // SAFETY: gives the processor to another thread.
        unsafe { windows_sys::Win32::System::Threading::Sleep(u32::from(tries > 200)) };
    }
}

/// Faults of title threads that met a change of mapping and went on after
/// it ([`came_back`]).
static MET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A title thread's access to `at` (`write`: a write) faulted. Whether it
/// can be made now: if a change of mapping is under way, after it.
///
/// The console changes one page's mapping and no other's. Here the rest of
/// a view is unmapped and mapped again ([`MAPPING`]), and a title thread that
/// uses a page of it just then, which the title never gave up, faulted
/// ("reserved, never committed", or read-only for the moment between our
/// forgetting a guarded block and its unmapping). It waits here instead.
/// Memory that is not there with no change under way is not waited for.
fn came_back(at: usize, write: bool) -> bool {
    let there = || {
        if !write {
            return readable_view(at);
        }
        // (A refresh may have guarded the page that came back.)
        open(&mut guards(), at, at + 1) != 0 || writable(at)
    };
    let before = changes();
    if there() || again_after_change(before, there) {
        MET.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    false
}

/// Whether `at` is in a committed page of a view that can be read.
fn readable_view(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        && info.Type == MEM_MAPPED
        && matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE)
}

/// Title memory that could not be written with what was to go there (what a
/// shader wrote, a title's copy): counted, and said at the 1st, 2nd, 4th, 8th
/// and so on. A page the title unmapped loses nothing by it; a page that is
/// there does.
pub(crate) fn lost(what: &'static str, at: usize, len: usize) {
    static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let there = writable(at);
        tracing::warn!(n, what, at = format_args!("{at:#x}"), len, there, "title memory not written");
    }
}


/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    // For the title's own threads ([`came_back`]).
    install();
    let met = MET.load(std::sync::atomic::Ordering::Relaxed);
    if met != 0 {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if met >= 2 * SAID.load(std::sync::atomic::Ordering::Relaxed) {
            SAID.store(met, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(met, "accesses of title threads that waited for a change of mapping");
        }
    }
    let changing = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    CHANGING.set((true, false));
    Remapping(changing)
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The runtime mapped title memory `[at, at + len)`: what it shows is new,
/// so it is no longer guarded (nor known unmapped), and read-write.
///
/// The view is there before we are told of it, and a copy's refresh on
/// another thread may have guarded its blocks in between (it finds blocks
/// it knew absent committed, and holds [`GUARDS`], which we wait for).
/// Forgetting such a block and leaving it read-only would make the title's
/// next write to it an access violation nobody takes (`on_write` finds it
/// neither guarded nor writable) and a kernel read into it fail, so the
/// write access is given back.
pub fn title_memory_remapped(at: usize, len: usize) {
    crate::texback::remapped(at, len);
    open(&mut title_memory_changed(at, len), at, at.saturating_add(len));
}

/// The runtime is about to unmap title memory `[at, at + len)`: it is
/// nothing of ours any more. Its protection goes with it. Until the change
/// is done ([`Remapping`]) no refresh guards what is there: one that did
/// before the unmapping would leave the address guarded, clean and known by
/// its bits ([`PUBLISHED`]) with no view behind it.
pub fn title_memory_unmapping(at: usize, len: usize) {
    crate::texback::remapped(at, len);
    let mut g = title_memory_changed(at, len);
    if CHANGING.get().0 && len != 0 {
        CHANGING.set((true, true));
        let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
        match g.changing.last_mut() {
            Some(before) if before.1 == first => before.1 = last,
            _ => g.changing.push((first, last)),
        }
    }
    let blocks: Vec<usize> = g.protected.range(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK)).collect();
    for block in blocks {
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
        PROTECTED.clear(block);
    }
}

/// The title is about to free or decommit memory of its own,
/// `[at, at + len)`, or with no length the whole allocation at `at`: what
/// was noted of its blocks (guarded, clean, absent) would be taken for true
/// of the next memory at the address.
pub fn title_memory_freed(at: usize, len: usize) {
    forget_reservations(at, len);
    crate::shadow::write_combined_freed(at, len);
    let mut g = guards();
    let first = at / BLOCK;
    let noted = [g.protected.range(first..).next(), g.absent.range(first..).next(), g.foreign.range(first..).next().copied()];
    let Some(noted) = noted.into_iter().flatten().min() else {
        return;
    };
    let end = if len != 0 {
        at.saturating_add(len).div_ceil(BLOCK)
    } else {
        allocation_end(at, noted * BLOCK).div_ceil(BLOCK)
    };
    if noted >= end {
        return;
    }
    let absent: Vec<usize> = g.absent.range(first..end).collect();
    for block in absent {
        g.absent.remove(block);
        if g.held.remove(block) {
            PUBLISHED.clear(block);
        }
    }
    let foreign: Vec<usize> = g.foreign.range(first..end).copied().collect();
    for block in foreign {
        g.foreign.remove(&block);
    }
    // (Memory that is still a view is not freed by that call, which fails:
    // it must not stay read-only.)
    open(&mut g, at, end * BLOCK);
}

/// The end of the allocation at `at`, if `inside` lies in it; else `at`.
fn allocation_end(at: usize, inside: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let ask = |address: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        (n != 0 && info.AllocationBase as usize == at)
            .then(|| (info.BaseAddress as usize).saturating_add(info.RegionSize))
    };
    let mut end = at;
    let mut next = ask(inside.max(at));
    while let Some(to) = next {
        end = to;
        next = ask(to);
    }
    end
}

/// Tells what keeps track of what title memory shows; the guards, with no
/// block of the range known unmapped.
fn title_memory_changed(at: usize, len: usize) -> std::sync::MutexGuard<'static, Guards> {
    forget_reservations(at, len);
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
    let mut g = guards();
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    // Nothing of the range is known any more: told as written at the next
    // asking anyway. (A bit left would keep a hole mapped there from being
    // known by its bits.)
    BESIDE.clear_all(range.start, range.end);
    let absent: Vec<usize> = g.absent.range(range.clone()).collect();
    for block in absent {
        g.absent.remove(block);
        if g.held.remove(block) {
            PUBLISHED.clear(block);
        }
    }
    let foreign: Vec<usize> = g.foreign.range(range.clone()).copied().collect();
    for block in foreign {
        g.foreign.remove(&block);
    }
    let aliased: Vec<usize> = g.aliased.range(range.clone()).collect();
    for block in aliased {
        g.unalias(block);
    }
    // What the title wrote again and again there was another page ([`hot`]).
    if hot().is_some() || cfg!(test) {
        g.opened.retain(|block, (_, hot)| hot.is_zero() || !range.contains(block));
    }
    g
}

/// The runtime's way to make title memory it mapped only in its books
/// real (`xmem`, `PORTSIDE_LAZY_VIEWS=1`): `(address, bytes)` makes every
/// such view that overlaps the range a mapping of the host's, and says
/// whether there was one (and all of them could be made).
static LAZY_VIEWS: std::sync::OnceLock<fn(usize, usize) -> bool> = std::sync::OnceLock::new();

/// The runtime maps title memory lazily: views it tells of (as mapped, by
/// [`title_memory_remapped`] and `title_memory_view`) may be no mapping of
/// the host's until something touches them. `materialize` makes them one.
pub fn use_lazy_views(materialize: fn(usize, usize) -> bool) {
    let _ = LAZY_VIEWS.set(materialize);
}

/// Makes title memory `[at, at + len)` that the runtime mapped lazily a
/// mapping of the host's ([`use_lazy_views`]); whether any of it was lazy.
/// Called before every touch of title memory the fault handler below does
/// not see: reads and writes through the kernel, protection changes, and
/// questions to Windows about the pages. (A fault in title memory, the
/// title's or ours, comes to [`install`]'s handler, which asks first.)
pub(crate) fn materialize(at: usize, len: usize) -> bool {
    match soft() {
        Some(soft) => (soft.materialize)(at, len.max(1)),
        None => LAZY_VIEWS.get().is_some_and(|f| f(at, len.max(1))),
    }
}

/// What the runtime gives for the views it keeps in its books alone
/// (`xmem`, `PORTSIDE_SOFT_VIEWS`): title memory it tells of as mapped
/// ([`title_memory_remapped`], `title_memory_view`) where the host has a
/// placeholder and no view, until the title's CPU touches it.
///
/// With these the GPU side leaves such a view as it is where it can: it
/// reads its bytes from the pages ([`SoftViews::read`], `crate::host`'s
/// reads; a texture all or partly in such views is read through a copy),
/// takes it for committed (`crate::texture::committed`) and guards it in
/// the books ([`protect_here`], [`protect_alias`]: no protection change, no
/// question to the host). Whatever else touches one makes it a mapping of
/// the host's first: a fault, the title's or ours (the handler below), and
/// what that handler does not see ([`materialize`]: our writes through the
/// kernel, the kernel's writes the runtime announces).
pub struct SoftViews {
    /// `(address, bytes)`: makes every such view that overlaps the range a
    /// mapping of the host's; whether there was one and all could be made.
    pub materialize: fn(usize, usize) -> bool,
    /// The same for an access that faulted: `(address, the code's address)`.
    pub fault: fn(usize, usize) -> bool,
    /// `(address, to, bytes)`: if such a view holds `address`, copies its
    /// bytes from there on to `to`, to the view's end at most, and says
    /// `(true, bytes copied)`; else `(false, n)`: the next `n` bytes (up to
    /// `bytes`) are in no such view, and are read as other memory is.
    pub read: fn(usize, *mut u8, usize) -> (bool, usize),
    /// `(address, bytes)`: the parts of the range such views show, in
    /// order, those that touch as one: `(address, bytes)`.
    pub runs: fn(usize, usize) -> Vec<(usize, usize)>,
}

static SOFT_VIEWS: std::sync::OnceLock<SoftViews> = std::sync::OnceLock::new();

/// The runtime keeps views in its books alone ([`SoftViews`]).
pub fn use_soft_views(hooks: SoftViews) {
    let _ = SOFT_VIEWS.set(hooks);
}

pub(crate) fn soft() -> Option<&'static SoftViews> {
    SOFT_VIEWS.get()
}

/// The parts of `[at, at + len)` that views in the runtime's books alone
/// show ([`SoftViews::runs`]); none without such views.
pub(crate) fn soft_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    match soft() {
        Some(soft) if len != 0 => (soft.runs)(at, len),
        _ => Vec::new(),
    }
}

/// Whether a view in the runtime's books alone shows all of `block`.
fn soft_block(block: usize) -> bool {
    soft_runs(block * BLOCK, BLOCK) == [(block * BLOCK, BLOCK)]
}

/// Since the start: blocks of views in the runtime's books alone guarded
/// there ([`protect_here`]), and such blocks guarded there as another view
/// of a page that is guarded ([`protect_alias`]).
static SOFT_GUARDS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`SOFT_GUARDS`], for the runtime's line about its views.
pub fn soft_view_guards() -> [u64; 2] {
    [0, 1].map(|i| SOFT_GUARDS[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// The runtime made a view it had in its books alone a mapping of the
/// host's, read-write, at `[at, at + len)` ([`SoftViews`]): from now on the
/// title writes through it without a fault. What was guarded of it in the
/// books is opened, and with it every other view of its pages
/// ([`open`]): all of them count as written at the next asking. Called when
/// the view is there (as [`title_memory_remapped`] is), with the runtime's
/// lock on its views held.
pub fn title_memory_made_real(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut g = guards();
    open(&mut g, at, at.saturating_add(len));
}

/// Mirrors whether [`install`] has registered the vectored handler so
/// [`guard_inner`] can check in O(1) without releasing `GUARDS`.
static INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
pub(crate) fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        // Non-AV exceptions (such as #UD for Intel emulation of console-only
        // instructions) are never guarded view faults and almost never ours.
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS {
            if let Some(exit) = crate::safecopy::failing_exit(r.ExceptionAddress as usize) {
                // SAFETY: the context the system passes, to go on from.
                unsafe { (*(*info).ContextRecord).Rip = exit as u64 };
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let _fault = crate::timeline::span("a fault looked at");
        const READ: usize = 0;
        const WRITE: usize = 1;
        // A fault of our own copies (`crate::safecopy`): whatever it is, if
        // it is not a block we guard, the copy fails and goes on from there.
        let ours = crate::safecopy::failing_exit(r.ExceptionAddress as usize);
        // SAFETY: as above.
        let context = unsafe { (*info).ContextRecord };
        let fail = move |exit: usize| {
            // SAFETY: the context the system passes, to go on from.
            unsafe { (*context).Rip = exit as u64 };
            EXCEPTION_CONTINUE_EXECUTION
        };
        // Memory the runtime mapped lazily: mapped now, and the access is
        // made again (any access, the title's or ours).
        if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            && r.NumberParameters >= 2
            && match soft() {
                // (Counted by whose code it was: the title's own touch of a
                // view is what the books cannot spare it.)
                Some(soft) => (soft.fault)(r.ExceptionInformation[1], r.ExceptionAddress as usize),
                None => materialize(r.ExceptionInformation[1], 1),
            }
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return match ours {
                Some(exit) => fail(exit),
                None if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                    && r.NumberParameters >= 2
                    && r.ExceptionInformation[0] == READ
                    && came_back(r.ExceptionInformation[1], false) =>
                {
                    EXCEPTION_CONTINUE_EXECUTION
                }
                None => EXCEPTION_CONTINUE_SEARCH,
            };
        }
        let at = r.ExceptionInformation[1];
        let block = at / BLOCK;
        if ours.is_none()
            && PROTECTED.any(block, block + 1)
            // SAFETY: the context the system passes, to go on from.
            && crate::titlewrite::store(unsafe { &mut *context }, at)
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if unlocked() && PROTECTED.any(block, block + 1) {
            if open_unlocked(block) {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // Another thread is opening it so: writable in a few
            // microseconds, with no lock waited for.
            let began = std::time::Instant::now();
            while OPENING.any(block, block + 1) && began.elapsed().as_micros() < 100 {
                // (The bit, not the system: see `OPEN_DONE`.)
                if OPEN_DONE.any(block, block + 1) {
                    #[cfg(feature = "diagnostics")]
                    crate::faultbook::note(crate::faultbook::What::Open, block, began.elapsed().as_nanos() as usize, 0);
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
                for _ in 0..64 {
                    std::hint::spin_loop();
                }
            }
            #[cfg(feature = "diagnostics")]
            FAULTS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // Another thread may have opened the block since this one faulted
        // (then nothing waits for the lock), and a copy may have guarded it
        // again since that (then it is ours again, not read-only for some
        // other reason).
        for _ in 0..3 {
            if !PROTECTED.any(block, block + 1) && writable(at) {
                #[cfg(feature = "diagnostics")]
                crate::faultbook::note(crate::faultbook::What::Open, block, 0, 0);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            #[cfg(feature = "diagnostics")]
            let began = std::time::Instant::now();
            // (Let go again before the next look: the runtime wants the
            // guards to end a change.)
            let mut g = guards();
            #[cfg(feature = "diagnostics")]
            let waited = began.elapsed();
            let opened = open(&mut g, at, at + 1);
            if opened != 0 {
                g.opened(block);
                drop(g);
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    let ns = waited.as_nanos().min(u128::from(u32::MAX)) as usize;
                    let held = (began.elapsed() - waited).as_nanos() as u64;
                    FAULTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    FAULTS[1].fetch_add(ns as u64, std::sync::atomic::Ordering::Relaxed);
                    FAULTS[2].fetch_add(held, std::sync::atomic::Ordering::Relaxed);
                    crate::faultbook::note(crate::faultbook::What::Fault, block, opened << 32 | ns, held);
                    crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        if writable(at) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        match ours {
            Some(exit) => fail(exit),
            None if came_back(at, true) => EXCEPTION_CONTINUE_EXECUTION,
            None => EXCEPTION_CONTINUE_SEARCH,
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| {
        unsafe { AddVectoredExceptionHandler(1, Some(on_write)) };
        INSTALLED.store(true, std::sync::atomic::Ordering::Release);
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// A runtime that keeps views in its books alone, for tests
/// ([`use_soft_views`]; one set of hooks for the whole test process).
#[cfg(test)]
pub(crate) mod test_books {
    /// What that runtime keeps in its books alone: address, bytes, and
    /// where their pages are (0: nowhere, never read); apart from each other.
    pub(crate) static IN_BOOKS: std::sync::Mutex<Vec<(usize, usize, usize)>> = std::sync::Mutex::new(Vec::new());

    /// Its hooks: the views are [`IN_BOOKS`], read from their pages; it
    /// makes none real itself.
    pub(crate) fn books() {
        super::use_soft_views(super::SoftViews {
            materialize: |_, _| false,
            fault: |_, _| false,
            read: |at, to, len| {
                let views = IN_BOOKS.lock().unwrap_or_else(|e| e.into_inner());
                let readable = |view: &&(usize, usize, usize)| view.2 != 0 && (view.0..view.0 + view.1).contains(&at);
                if let Some(&(base, bytes, pages)) = views.iter().find(readable) {
                    let n = (base + bytes - at).min(len);
                    // SAFETY: the test's pages hold the view's bytes, and
                    // its `to` as many as it asked for.
                    unsafe { std::ptr::copy_nonoverlapping((pages + (at - base)) as *const u8, to, n) };
                    return (true, n);
                }
                let next = views.iter().filter(|view| view.2 != 0).map(|view| view.0).filter(|&base| base > at).min();
                (false, next.map_or(len, |next| (next - at).min(len)))
            },
            runs: |at, len| {
                let views = IN_BOOKS.lock().unwrap_or_else(|e| e.into_inner());
                let mut runs: Vec<(usize, usize)> = views
                    .iter()
                    .map(|&(base, bytes, _)| (base.max(at), (base + bytes).min(at + len)))
                    .filter(|&(from, to)| from < to)
                    .map(|(from, to)| (from, to - from))
                    .collect();
                runs.sort_unstable();
                runs
            },
        });
    }
}

#[cfg(test)]
mod parts_tests {
    use super::*;

    #[test]
    fn the_parts_of_a_page_written_since_it_was_taken() {
        let mut j = Journal {
            written: WrittenTable::new(),
            parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
        };
        assert_eq!(j.parts_since(7, 0), WHOLE);
        assert_eq!(j.note(7, WHOLE, 3), 0);
        // Parts 0 and 5 at 4, part 5 again at 6: at 2 the whole page is due.
        assert_eq!(j.note(7, 0b10_0001, 4), 3);
        assert_eq!(j.note(7, 0b10_0000, 6), 4);
        assert_eq!(j.parts_since(7, 2), WHOLE);
        assert_eq!(j.parts_since(7, 3), 0b10_0001);
        assert_eq!(j.parts_since(7, 4), 0b10_0000);
        assert_eq!(j.parts_since(7, 5), 0b10_0000);
        assert_eq!(j.parts_since(7, 6), 0);
        // Written whole: all of it, whoever took it before.
        assert_eq!(j.note(7, WHOLE, 8), 6);
        assert_eq!(j.parts_since(7, 7), WHOLE);
        // A page never written before: what was not named was never written.
        assert_eq!(j.note(9, 0b100, 9), 0);
        assert_eq!(j.parts_since(9, 5), 0b100);
    }

    #[test]
    fn written_table_summaries_and_queries_match_btree() {
        let mut t = WrittenTable::new();
        assert_eq!(t.range_vec(0, 200), []);
        assert!(t.all_at_most(0, 200, 0));

        // Across 4 MiB chunks (64 pages) and across 4 GiB segments (65,536 pages), plus overflow.
        let entries = [
            (0usize, 3u64),
            (63, 5),
            (64, 10),
            (130, 2),
            (WrittenTable::SEG_PAGES + 5, 7),
            (WrittenTable::MAX_PAGES + 3, 12),
        ];
        for &(p, w) in &entries {
            assert_eq!(t.insert(p, w), 0);
            assert_eq!(t.get(p), Some(w));
        }
        assert_eq!(t.insert(64, 11), 10);
        assert_eq!(t.range_vec(0, 150), [(0, 3), (63, 5), (64, 11), (130, 2)]);
        assert_eq!(t.range_vec(64, 130), [(64, 11)]);
        assert!(t.all_at_most(0, 64, 5));
        assert!(!t.all_at_most(0, 64, 4));
        assert!(t.all_at_most(65, 130, 0));
        assert!(t.all_at_most(0, WrittenTable::SEG_PAGES + 6, 11));
        assert!(!t.all_at_most(0, WrittenTable::MAX_PAGES + 4, 11));
        assert!(t.all_at_most(0, WrittenTable::MAX_PAGES + 4, 12));

        let taken = [3u64, 0, 0, 5]; // pages 63..67
        assert!(t.all_within(63, 67, &taken, 11));
        assert!(!t.all_within(63, 67, &taken, 5));
        let taken_exact = [5u64, 11, 1, 1];
        assert!(t.all_within(63, 67, &taken_exact, 0));
    }

    #[test]
    fn written_table_dirty_since_skips_clean_chunks() {
        let mut t = WrittenTable::new();
        // Track 200 pages starting at page 10 (spans 4 MiB chunks 0..=3).
        let base = 10usize;
        let count = 200usize;
        let mut seen = TrackedSeen::new(base, count);
        t.insert(12, 3);
        t.insert(70, 5);
        t.insert(190, 7);

        let mut out = Vec::new();
        // Partial take on [10..71) with page 70 treated as partial (`full_last = 70`):
        // chunk 0 (pages 10..64) is fully covered, chunk 1 (pages 64..128) is not.
        t.dirty_since((10, 71), base, (10, 70), &mut seen, &mut out);
        assert_eq!(out, [(12, 3), (70, 5)]);
        seen.pages[12 - base] = 3;
        assert_eq!(seen.clean_4m[0], 3);
        assert_eq!(seen.clean_4m[1], 0, "partial chunk must stay uncleaned");

        // Full take on [10..210): chunk 0 is skipped via clean_4m, page 70 is still dirty, page 190 is new.
        out.clear();
        t.dirty_since((10, 210), base, (10, 210), &mut seen, &mut out);
        assert_eq!(out, [(70, 5), (190, 7)]);
        seen.pages[70 - base] = 5;
        seen.pages[190 - base] = 7;

        // Re-taking with no new writes returns empty and skips every chunk.
        out.clear();
        t.dirty_since((10, 210), base, (10, 210), &mut seen, &mut out);
        assert!(out.is_empty());

        // A new write in chunk 1 advances max_4m past clean_4m[1] and is reported alone.
        t.insert(72, 9);
        out.clear();
        t.dirty_since((10, 210), base, (10, 210), &mut seen, &mut out);
        assert_eq!(out, [(72, 9)]);
    }

    #[test]
    fn asking_hold_many_allows_disjoint_and_blocks_overlap() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        // Use high synthetic page indices disjoint from any real VirtualAlloc test addresses.
        let b = 0x4000_0000usize;
        let guard = Asking::hold_many(vec![(b + 10, b + 20), (b + 100, b + 120)]);
        // A disjoint interval (e.g. descriptor heap sync) acquires immediately.
        let disjoint = Asking::hold(b + 40, b + 60);
        drop(disjoint);
        // An overlapping interval waits until `guard` is dropped.
        let entered = Arc::new(AtomicBool::new(false));
        let entered_clone = entered.clone();
        let handle = std::thread::spawn(move || {
            let _g = Asking::hold(b + 115, b + 130);
            entered_clone.store(true, Ordering::Release);
        });
        std::thread::sleep(std::time::Duration::from_millis(15));
        assert!(!entered.load(Ordering::Acquire), "overlapping interval must wait");
        drop(guard);
        handle.join().unwrap();
        assert!(entered.load(Ordering::Acquire));
    }

    #[test]
    fn blocks_all_in_matches_range_count_across_word_and_piece_boundaries() {
        let mut b = Blocks::new();
        assert!(b.all_in(10, 10));
        assert!(!b.all_in(10, 11));
        // Span across 64-bit word boundaries and across a 4 GiB piece boundary (`IN_PIECE = 65536`).
        let start = Blocks::IN_PIECE - 130;
        let end = Blocks::IN_PIECE + 135;
        b.insert_all(start..end);
        assert!(b.all_in(start, end));
        assert!(b.all_in(start + 1, end - 1));
        assert!(b.all_in(Blocks::IN_PIECE - 1, Blocks::IN_PIECE + 1));
        assert!(!b.all_in(start - 1, end));
        assert!(!b.all_in(start, end + 1));
        // Clearing one bit anywhere in the range makes `all_in` return false.
        for hole in [start, start + 63, Blocks::IN_PIECE - 1, Blocks::IN_PIECE, end - 1] {
            b.remove(hole);
            assert!(!b.all_in(start, end), "missing bit {hole}");
            assert!(b.all_in(start, hole));
            assert!(b.all_in(hole + 1, end));
            b.insert(hole);
            assert!(b.all_in(start, end));
        }
    }

    #[test]
    fn written_table_visit_stale_and_all_clean_with_4m_watermarks() {
        let mut t = WrittenTable::new();
        let base = 10usize;
        let count = 200usize; // spans 4 MiB chunks 0..=3
        let chunk_base = base >> CHUNK_BITS;
        let chunk_count = (((base + count - 1) >> CHUNK_BITS) + 1) - chunk_base;
        let mut pages = vec![5u64; count];
        pages[5] = 0; // page 15 never copied whole
        pages[70] = 3; // page 80 copied at 3
        let mut clean_4m = vec![0u64; chunk_count];
        let recompute = |pages: &[u64], clean_4m: &mut [u64]| {
            for (c, slot) in clean_4m.iter_mut().enumerate() {
                let gchunk = chunk_base + c;
                let lo = (gchunk << CHUNK_BITS).max(base) - base;
                let hi = ((gchunk + 1) << CHUNK_BITS).min(base + count) - base;
                *slot = pages[lo..hi].iter().copied().min().unwrap_or(0);
            }
        };
        recompute(&pages, &mut clean_4m);
        assert_eq!(clean_4m, [0, 3, 5, 5]);

        t.insert(12, 4); // <= 5, clean
        t.insert(80, 6); // > 3, stale
        t.insert(140, 5); // == 5, clean (chunk 2 skipped via clean_4m)
        t.insert(190, 9); // > 5, stale

        let view = CopiedView {
            base,
            pages: &pages,
            chunk_base,
            clean_4m: &clean_4m,
        };
        let mut stale = Vec::new();
        t.visit_stale((base, base + count), &view, 0, |p, taken, w| stale.push((p, taken, w)));
        assert_eq!(stale, [(15, 0, 0), (80, 3, 6), (190, 5, 9)]);
        assert!(!t.all_clean((base, base + count), &view, 0));
        assert!(t.all_clean((128, 190), &view, 0));
        // With `ranged = 6`, page 15 (`taken = 6`) and page 80 (`w = 6 <= 6`) are clean; only 190 is stale.
        stale.clear();
        t.visit_stale((base, base + count), &view, 6, |p, taken, w| stale.push((p, taken, w)));
        assert_eq!(stale, [(190, 6, 9)]);
        assert!(t.all_clean((base, 190), &view, 6));
        assert!(t.all_clean((base, base + count), &view, 9));
    }

    #[test]
    fn refused_spans_and_unwatched_overlap_skipped_by_group_for_ask() {
        // Use synthetic high page addresses disjoint from real allocations.
        let b = 0x5000_0000usize;
        cache_reservation(b + 100, b + 120, false);
        cache_refused_span(b + 200, b + 204);
        let pieces = [
            (b + 10, b + 12),   // unknown -> asked
            (b + 98, b + 105),  // overlaps unwatched [100..120) -> skipped
            (b + 105, b + 115), // inside unwatched [100..120) -> skipped
            (b + 200, b + 204), // exact refused span -> skipped
            (b + 300, b + 304), // unknown -> asked
        ];
        let groups = group_for_ask(&pieces, 4);
        assert_eq!(groups, [0..1, 4..5]);
        forget_reservations(b * PAGE, 400 * PAGE);
        let groups_after = group_for_ask(&pieces, 4);
        assert_eq!(groups_after, [0..1, 1..3, 3..4, 4..5]);
    }

    #[test]
    fn same_span_coalesces_wider_gap_than_cross_span_in_group_for_ask() {
        // Synthetic high page addresses disjoint from real allocations and other tests.
        let b = 0x5100_0000usize;
        // Two adjacent validated MEM_WRITE_WATCH reservations and one unwatched reservation.
        cache_reservation(b, b + 200, true);
        cache_reservation(b + 200, b + 300, true);
        cache_reservation(b + 300, b + 350, false);
        let pieces = [
            (b + 10, b + 12),   // 0: span A
            (b + 40, b + 44),   // 1: span A (gap 28 > 4, <= 64 -> coalesces with 0!)
            (b + 120, b + 122), // 2: span A (gap 76 > 64 -> new group!)
            (b + 198, b + 200), // 3: span A (gap 76 > 64 -> new group!)
            (b + 200, b + 204), // 4: span B (gap 0 across span boundary -> MUST NOT coalesce with 3!)
            (b + 230, b + 232), // 5: span B (gap 26 > 4, <= 64 -> coalesces with 4!)
            (b + 310, b + 312), // 6: unwatched -> skipped!
            (b + 500, b + 502), // 7: unknown reservation
            (b + 520, b + 522), // 8: unknown reservation (gap 18 > 4 -> MUST NOT coalesce with 7!)
            (b + 524, b + 526), // 9: unknown reservation (gap 2 <= 4 -> coalesces with 8!)
        ];
        let groups = group_for_ask_with(&pieces, 4, 64);
        assert_eq!(groups, [0..2, 2..3, 3..4, 4..6, 7..8, 8..10]);
        forget_reservations(b * PAGE, 600 * PAGE);
    }

    #[test]
    fn published_blocks_matches_separate_bitmaps() {
        // Synthetic high blocks (~80 TiB, well inside 128 TiB address space and
        // disjoint from real Windows allocations), crossing a 4 GiB piece boundary.
        let base = 20_000 * Bits::IN_PIECE - 5;
        let end = base + 12;
        for b in base..end {
            PUBLISHED.set(b);
        }
        assert!(published_blocks(base, end));
        assert!(!published_blocks(base, base));
        assert!(!published_blocks(base - 1, end));
        // Each dirty table must clear `published_blocks` independently.
        BESIDE.set(base + 6);
        assert!(!published_blocks(base, end));
        assert!(published_blocks(base, base + 6));
        BESIDE.clear(base + 6);
        assert!(published_blocks(base, end));

        OPENING.set(base + 4);
        assert!(!published_blocks(base, end));
        OPENING.clear(base + 4);
        assert!(published_blocks(base, end));

        TOLD.set(base + 11);
        assert!(!published_blocks(base, end));
        TOLD.clear(base + 11);
        assert!(published_blocks(base, end));

        PUBLISHED.clear_all(base, end);
        assert!(!published_blocks(base, end));
    }

    #[test]
    fn parse_hot_ms_defaults_to_off_and_accepts_explicit_ms() {
        assert_eq!(parse_hot_ms(None), 0.0);
        assert_eq!(parse_hot_ms(Some("")), 0.0);
        assert_eq!(parse_hot_ms(Some("not-a-number")), 0.0);
        assert_eq!(parse_hot_ms(Some("NaN")), 0.0);
        assert_eq!(parse_hot_ms(Some("inf")), 0.0);
        assert_eq!(parse_hot_ms(Some("0")), 0.0);
        assert_eq!(parse_hot_ms(Some(" 0.0 ")), 0.0);
        assert_eq!(parse_hot_ms(Some("-5")), 0.0);
        assert_eq!(parse_hot_ms(Some("25")), 25.0);
        assert_eq!(parse_hot_ms(Some(" 120.5 ")), 120.5);
        assert_eq!(parse_hot_ms(Some("999999999")), 1e6);
    }

    #[test]
    fn parse_same_span_gap_defaults_to_2_mib_and_supports_overrides() {
        assert_eq!(parse_same_span_gap_bytes(None, None), 2 << 20);
        assert_eq!(parse_same_span_gap_bytes(Some(""), Some("bad")), 2 << 20);
        assert_eq!(parse_same_span_gap_bytes(Some("4"), None), 4 << 20);
        assert_eq!(parse_same_span_gap_bytes(Some(" 0 "), None), 0);
        assert_eq!(parse_same_span_gap_bytes(None, Some("3072")), 3 << 20);
        assert_eq!(parse_same_span_gap_bytes(Some("8"), Some("1024")), 8 << 20);
    }

    #[test]
    fn collapse_strict_pages_dedups_overlaps_but_preserves_touching() {
        let mut ranges = vec![
            (20, 30),
            (10, 15),
            (10, 15), // exact duplicate -> collapses
            (12, 18), // strictly overlaps (10, 15) -> merges to (10, 18)
            (18, 20), // merely touches (10, 18) and (20, 30) -> must stay separate
            (25, 28), // contained inside (20, 30) -> collapses
            (29, 35), // strictly overlaps (20, 30) -> merges to (20, 35)
        ];
        collapse_strict_pages(&mut ranges);
        assert_eq!(ranges, vec![(10, 18), (18, 20), (20, 35)]);
    }

    #[test]
    fn coalesce_block_runs_sorts_dedups_and_merges_contiguous() {
        assert_eq!(coalesce_block_runs(Vec::new()), Vec::<(usize, usize)>::new());
        assert_eq!(coalesce_block_runs(vec![7]), vec![(7, 8)]);
        assert_eq!(
            coalesce_block_runs(vec![10, 5, 6, 10, 11, 12, 4, 20, 19, 6]),
            vec![(4, 7), (10, 13), (19, 21)]
        );
    }

    #[test]
    fn partition_lpt_balances_skewed_group_loads() {
        assert!(partition_lpt(&[], 4).is_empty());
        assert!(partition_lpt(&[10, 20], 0).is_empty());
        assert_eq!(partition_lpt(&[10, 30], 4), vec![vec![1], vec![0]]);
        let lens = [100usize, 10, 80, 70, 50, 40, 20, 30];
        let buckets = partition_lpt(&lens, 3);
        assert_eq!(buckets.len(), 3);
        let mut seen: Vec<usize> = buckets.iter().flatten().copied().collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..lens.len()).collect::<Vec<_>>());
        let loads: Vec<usize> = buckets.iter().map(|b| b.iter().map(|&i| lens[i]).sum()).collect();
        let max_load = loads.iter().copied().max().unwrap_or(0);
        let min_load = loads.iter().copied().min().unwrap_or(0);
        assert!(max_load - min_load <= 20, "unbalanced LPT loads: {loads:?}");
    }

    #[test]
    fn any_guarded_tracks_protected_blocks_and_boundaries() {
        // Synthetic high blocks (~80.02 TiB, disjoint from real allocations and other tests).
        let base = 20_005 * Bits::IN_PIECE - 2;
        let b0 = base * BLOCK;
        let b1 = (base + 1) * BLOCK;
        let b2 = (base + 2) * BLOCK;
        let b3 = (base + 3) * BLOCK;
        let b4 = (base + 4) * BLOCK;

        // Empty and inverted ranges are always false, even when non-block-aligned.
        assert!(!any_guarded(b1 + 123, b1 + 123));
        assert!(!any_guarded(b2, b1));
        assert!(!any_guarded(b0, b4));

        PROTECTED.set(base + 1);
        PROTECTED.set(base + 2);
        // Empty range inside a guarded block still returns false.
        assert!(!any_guarded(b1 + 100, b1 + 100));
        // Adjacent non-overlapping ranges stay false.
        assert!(!any_guarded(b0, b1));
        assert!(!any_guarded(b3, b4));
        // Any partial or multi-block overlap returns true.
        assert!(any_guarded(b1, b1 + 1));
        assert!(any_guarded(b1 + BLOCK - 1, b2 + 1));
        assert!(any_guarded(b0 + 10, b1 + 1));
        assert!(any_guarded(b2 + 4096, b4));

        PROTECTED.clear_all(base, base + 4);
        assert!(!any_guarded(b0, b4));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // The journal may hold pages of another test's memory that was here.
        let (none, before) = writes(start, end, false).expect("watched");
        assert!(before.iter().all(|&(_, w)| w < none), "{before:?}");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        let new = |w: Vec<(usize, u64)>| w.into_iter().filter(|w| w.1 > none).collect::<Vec<_>>();
        assert_eq!(new(after), [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(new(again), [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// `PORTSIDE_SUBMIT_EARLY`: milliseconds, off unless given.
    #[test]
    fn rounds_ahead_are_off_unless_asked_for() {
        use std::time::Duration;
        assert_eq!(parse_idle_every(None), None);
        assert_eq!(parse_idle_every(Some("0")), None);
        assert_eq!(parse_idle_every(Some("off")), None);
        assert_eq!(parse_idle_every(Some("-1")), None);
        assert_eq!(parse_idle_every(Some(" 1 ")), Some(Duration::from_millis(1)));
        assert_eq!(parse_idle_every(Some("0.5")), Some(Duration::from_micros(500)));
    }

    /// A round ahead ([`ask_idle`]) asks about what a submission's asking
    /// found written, and loses nothing: what the title wrote before the
    /// round is in the journal from the round, what it wrote after is found
    /// by the next submission's asking, and a host copy that took the memory
    /// before all of it sees every page written since.
    #[test]
    fn rounds_ahead_ask_what_submissions_found_written_and_lose_nothing() {
        const SIZE: usize = 8 * PAGE;
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + SIZE);
        let (first, last) = (p / PAGE, p / PAGE + 8);
        // SAFETY: committed pages of ours.
        let write = |k: usize| unsafe { ((p + k * PAGE + 8) as *mut u8).write_volatile(1) };
        let noted = |k: usize| journal().written.get(first + k);
        let ours = || IDLE.lock().unwrap().0.keys().any(|&(a, b)| a < last && first < b);
        // A host copy takes all of it.
        let (taken, _) = writes(start, end, false).expect("watched");
        // The title writes, a submission's asking finds it: the rounds know.
        write(1);
        IDLE_RECORD.with(|r| r.set(true));
        ask_once(&[(start, end)]);
        IDLE_RECORD.with(|r| r.set(false));
        ask_once_end();
        let submitted = noted(1).expect("found by the submission");
        assert!(submitted > taken);
        assert!(ours());
        // A round cut short at once asks about nothing.
        assert_eq!(ask_idle(&|| true), (0, 0, true));
        // The title writes again: a round finds it, before any submission asks.
        write(3);
        let (asked, found, cut) = ask_idle(&|| false);
        assert!(asked >= 1 && found >= 1 && !cut, "{asked} {found} {cut}");
        let early = noted(3).expect("found by the round");
        assert!(early > submitted);
        // The title writes after the round: the next submission's asking finds it.
        write(5);
        ask_once(&[(start, end)]);
        ask_once_end();
        let after = noted(5).expect("found by the submission after the round");
        assert!(after > early);
        assert_eq!(noted(3), Some(early), "the round's answer stands");
        assert_eq!(noted(1), Some(submitted));
        // What the copy that took all of it first sees written since: everything.
        let (_, since) = writes(start, end, false).expect("watched");
        let since: Vec<usize> = since.into_iter().filter(|&(_, w)| w > taken).map(|(page, _)| page - first).collect();
        assert_eq!(since, [1, 3, 5]);
        // A round that finds nothing written keeps the span a while all the same.
        assert!(ask_idle(&|| false).0 >= 1);
        assert!(ours());
        title_memory_freed(start, SIZE);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        // (Not asked again: memory freed here may be another test's soon.)
        IDLE.lock().unwrap().0.retain(|&(a, b), _| !(a < last && first < b));
    }

    /// `PORTSIDE_ASK_BY_RESERVATION`: the groups of one reservation known to
    /// be write-watched are one job, on one thread; the others are each
    /// alone, as all were before.
    #[test]
    fn the_groups_of_one_reservation_are_one_job() {
        // Synthetic high page addresses disjoint from real allocations and other tests.
        let b = 0x5200_0000usize;
        let (r1, r2, r3) = (b, b + 4096, b + 8192);
        cache_reservation(r1, r1 + 1024, true);
        cache_reservation(r2, r2 + 1024, true);
        cache_reservation(r3, r3 + 1024, false);
        let spans = [
            (r1, r1 + 16),
            (r1 + 100, r1 + 140),
            (r1 + 900, r1 + 1024),
            // In no reservation noted.
            (r1 + 2000, r1 + 2010),
            (r2 + 5, r2 + 9),
            (r2 + 600, r2 + 700),
            // Not write-watched (as if): alone.
            (r3 + 1, r3 + 2),
            (r3 + 10, r3 + 20),
        ];
        let jobs = reservation_jobs(&spans, true);
        assert_eq!(jobs, [vec![0, 1, 2], vec![3], vec![4, 5], vec![6], vec![7]]);
        // A reservation's groups are on one thread, in order.
        let plan = plan_by_jobs(&spans, &jobs, 4);
        assert_eq!(plan.len(), 4);
        assert!(plan.iter().any(|b| b.starts_with(&[0, 1, 2])), "{plan:?}");
        assert!(plan.iter().any(|b| b.windows(2).any(|w| w == [4, 5])), "{plan:?}");
        let mut all: Vec<usize> = plan.concat();
        all.sort_unstable();
        assert_eq!(all, (0..spans.len()).collect::<Vec<_>>(), "every group once");
        // Off: each group alone, spread by size as before.
        let alone = reservation_jobs(&spans, false);
        assert_eq!(alone, (0..spans.len()).map(|i| vec![i]).collect::<Vec<_>>());
        let lens: Vec<usize> = spans.iter().map(|&(a, b)| b - a).collect();
        assert_eq!(plan_by_jobs(&spans, &alone, 4), partition_lpt(&lens, 4));
        for r in [r1, r2, r3] {
            forget_reservations(r * PAGE, 1024 * PAGE);
        }
    }

    /// A submission's asking of real write-watched memory, with the groups
    /// of one reservation asked on one thread one after the other
    /// ([`by_reservation`]): every page the title wrote in its ranges before
    /// the asking is in the journal from it, a write after it is found by the
    /// next asking, and memory between the groups that no asking covered
    /// keeps the kernel's bit until one does. Nothing is lost.
    #[test]
    fn a_reservation_asked_on_one_thread_loses_nothing() {
        const MB: usize = 1 << 20;
        let alloc = |size: usize| {
            let kind = MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH;
            // SAFETY: a fresh write-watched allocation, freed at the end.
            let p = unsafe { VirtualAlloc(std::ptr::null(), size, kind, PAGE_READWRITE) } as usize;
            assert_ne!(p, 0);
            p
        };
        let (a, b) = (alloc(16 * MB), alloc(2 * MB));
        // SAFETY: committed pages of ours.
        let write = |at: usize| unsafe { ((at + 8) as *mut u8).write_volatile(1) };
        let noted = |at: usize| journal().written.get(at / PAGE).unwrap_or(0);
        // Three groups of `a`, 4 MB apart (more than a reservation's groups
        // are joined over), and all of `b`.
        let ranges = [(a, a + MB), (a + 5 * MB, a + 6 * MB), (a + 10 * MB, a + 11 * MB), (b, b + 2 * MB)];
        let gap = a + 3 * MB;
        // A host copy takes all of it.
        let took = |at: usize, len: usize| writes(at, at + len, false).expect("watched").0;
        let taken = took(a, 16 * MB).max(took(b, 2 * MB));
        // The first asking notes the reservations.
        ask_once(&ranges);
        ask_once_end();
        let mut pieces: Vec<(usize, usize)> = ranges.iter().map(|&(s, e)| (s / PAGE, e.div_ceil(PAGE))).collect();
        pieces.sort_unstable();
        let spans: Vec<(usize, usize)> = group_for_ask(&pieces, ahead_gap())
            .into_iter()
            .map(|g| (pieces[g.start].0, pieces[g.end - 1].1))
            .collect();
        assert_eq!(spans.len(), 4, "{spans:?}");
        let jobs = reservation_jobs(&spans, true);
        let in_a = |&g: &usize| spans[g].0 >= a / PAGE && spans[g].1 <= (a + 16 * MB) / PAGE;
        assert_eq!(jobs.len(), 2, "{jobs:?}");
        assert!(jobs.iter().any(|job| job.len() == 3 && job.iter().all(in_a)), "{jobs:?}");
        // The title writes in every group, and between two of `a`'s.
        let pages = [a + 100, a + 5 * MB + 4096, a + 11 * MB - 4096, b + MB];
        for &at in &pages {
            write(at);
        }
        write(gap);
        ask_once(&ranges);
        ask_once_end();
        let asked: Vec<u64> = pages.iter().map(|&at| noted(at)).collect();
        assert!(asked.iter().all(|&n| n > taken), "every write before the asking noted: {asked:?}, {taken}");
        assert!(noted(gap) <= taken, "nothing asked about the gap");
        // A write after the asking: the next one finds it.
        write(pages[1]);
        ask_once(&ranges);
        ask_once_end();
        assert!(noted(pages[1]) > asked[1]);
        assert_eq!(noted(pages[0]), asked[0], "an answer stands");
        // The gap kept the kernel's bit: whoever asks about it is told.
        let since = |at: usize, len: usize| {
            let (_, written) = writes(at, at + len, false).expect("watched");
            written.into_iter().filter(|&(_, w)| w > taken).map(|(page, _)| page).collect::<Vec<_>>()
        };
        let mut want: Vec<usize> = [pages[0], gap, pages[1], pages[2]].iter().map(|&at| at / PAGE).collect();
        want.sort_unstable();
        assert_eq!(since(a, 16 * MB), want);
        assert_eq!(since(b, 2 * MB), [pages[3] / PAGE]);
        for (p, size) in [(a, 16 * MB), (b, 2 * MB)] {
            title_memory_freed(p, size);
            // SAFETY: our allocation.
            unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// The measurement behind [`by_reservation`] (not a check: run with
    /// `--ignored --nocapture`): askings of parts of one reservation on four
    /// threads at once, and of four reservations, against one asking alone.
    #[test]
    #[ignore]
    fn askings_of_one_reservation_wait_for_each_other() {
        const PART: usize = 16 << 20;
        let ask = |at: usize| {
            use windows_sys::Win32::System::Memory::GetWriteWatch;
            let mut found = vec![0usize; PART / KERNEL_PAGE];
            let (mut count, mut granularity) = (found.len(), 0u32);
            let began = std::time::Instant::now();
            // SAFETY: the answer buffer holds `count` entries.
            let failed =
                unsafe { GetWriteWatch(1, at as *const _, PART, found.as_mut_ptr().cast(), &mut count, &mut granularity) };
            assert_eq!(failed, 0);
            began.elapsed().as_secs_f64() * 1e6
        };
        let alloc = |size: usize| {
            let kind = MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH;
            // SAFETY: a fresh write-watched allocation, freed at the end.
            let p = unsafe { VirtualAlloc(std::ptr::null(), size, kind, PAGE_READWRITE) } as usize;
            assert_ne!(p, 0);
            for k in 0..size / KERNEL_PAGE {
                // SAFETY: committed pages of ours.
                unsafe { ((p + k * KERNEL_PAGE) as *mut u8).write_volatile(1) };
            }
            p
        };
        let one = alloc(4 * PART);
        let apart: Vec<usize> = (0..4).map(|_| alloc(PART)).collect();
        let quarters: Vec<usize> = (0..4).map(|k| one + k * PART).collect();
        for (name, parts) in [("one reservation", quarters), ("four reservations", apart.clone())] {
            for &p in &parts {
                ask(p);
            }
            let alone = ask(parts[0]);
            // (Let go together: a barrier wakes them one after the other.)
            let (go, ready) = (std::sync::atomic::AtomicBool::new(false), std::sync::atomic::AtomicUsize::new(0));
            let epoch = std::time::Instant::now();
            let (go, ready, ask) = (&go, &ready, &ask);
            let mut spans: Vec<(f64, f64)> = std::thread::scope(|s| {
                let asking: Vec<_> = parts
                    .iter()
                    .map(|&p| {
                        s.spawn(move || {
                            ready.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            while !go.load(std::sync::atomic::Ordering::Acquire) {
                                std::hint::spin_loop();
                            }
                            let began = epoch.elapsed().as_secs_f64() * 1e6;
                            (began, began + ask(p))
                        })
                    })
                    .collect();
                while ready.load(std::sync::atomic::Ordering::SeqCst) < parts.len() {
                    std::hint::spin_loop();
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
                go.store(true, std::sync::atomic::Ordering::Release);
                asking.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let from = spans.iter().map(|s| s.0).fold(f64::MAX, f64::min);
            spans.sort_by(|x, y| x.1.total_cmp(&y.1));
            let ends: Vec<f64> = spans.iter().map(|s| s.1 - from).collect();
            eprintln!("{name}: one asking alone {alone:.0} us; four at once ended at {ends:.0?} us");
        }
        for p in std::iter::once(one).chain(apart) {
            // SAFETY: our allocation.
            unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        }
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // Before the view goes, as the runtime does: the address may be
        // another test's the moment it is free.
        title_memory_unmapping(view, 2 * BLOCK);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
    }

    /// A placeholder of `blocks` blocks, each its own.
    fn placeholder(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder, split.
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(
                    VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                    0
                );
            }
            p
        }
    }

    /// Private memory of `protect` in place of the placeholder of one block.
    fn private_at(at: usize, protect: u32) {
        use windows_sys::Win32::System::Memory::{MEM_REPLACE_PLACEHOLDER, VirtualAlloc2};
        // SAFETY: our placeholder.
        let got = unsafe {
            VirtualAlloc2(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const _,
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                protect,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(got as usize, at);
    }

    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data the query fills in.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            info.Protect
        }
    }

    /// A refresh between the opening of a kernel read's destination and the
    /// read itself leaves it open: the read lands, and is seen.
    #[test]
    fn a_refresh_leaves_open_what_the_kernel_is_writing() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let pages = |block: usize| at / PAGE + block..at / PAGE + block + 1;
        assert!(writes(at, at + 2 * BLOCK, true).is_some());
        assert!(published(at, at + 2 * BLOCK) || !light());
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        file.rewind().unwrap();
        let writing = kernel_writing(at + 100, 13);
        // The refresh: the block being written is new to it every time, and
        // stays open; the other is as it was.
        for _ in 0..2 {
            assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
            let (now, found) = writes(at, at + BLOCK, true).expect("a view");
            assert!(found.contains(&(at / PAGE, now)));
            assert!(writable(at) && !writable(at + BLOCK));
            assert!(!published(at, at + BLOCK));
        }
        // SAFETY: 13 bytes of our view, nothing else refers to them.
        let into = unsafe { std::slice::from_raw_parts_mut((at + 100) as *mut u8, 13) };
        assert_eq!(file.read(into).expect("the kernel's write lands"), 13);
        assert_eq!(into, b"from the disk");
        drop(writing);
        // Seen by the next refresh, and guarded again.
        assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
        assert!(!writable(at));
        assert_eq!(guard(at, at + 2 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// A hole the kernel is to write is no known hole meanwhile, nor is one
    /// the runtime has begun to change; after that it is again.
    #[test]
    fn what_is_left_alone_is_no_known_hole() {
        let p = placeholder(3);
        let known = |block: usize| published(p + block * BLOCK, p + (block + 1) * BLOCK);
        let ask = || writes(p, p + 3 * BLOCK, true).expect("as a view");
        ask();
        let holes = known_holes();
        assert!((0..3).all(known) == holes);
        let writing = kernel_writing(p + BLOCK + 5, 100);
        for _ in 0..2 {
            assert!(known(0) == holes && !known(1) && known(2) == holes);
            let (now, written) = ask();
            assert!(written.contains(&(p / PAGE + 1, now)));
            assert!(written.iter().all(|w| w.0 == p / PAGE + 1 || w.1 < now));
        }
        assert!(!guards().held.contains(p / BLOCK + 1));
        drop(writing);
        ask();
        assert!((0..3).all(known) == holes);
        {
            let _changing = title_memory_remapping();
            title_memory_unmapping(p, BLOCK);
            ask();
            assert!(!known(0) && !guards().held.contains(p / BLOCK));
        }
        ask();
        assert!((0..3).all(known) == holes);
        title_memory_freed(p, BLOCK);
        assert!(!known(0) && !guards().held.contains(p / BLOCK));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A refresh during a change of mapping guards nothing the runtime has
    /// begun to unmap: no note of it stays behind.
    #[test]
    fn nothing_is_guarded_between_our_forgetting_it_and_its_unmapping() {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of a block, mapped read-write.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        assert!(writes(at, at + BLOCK, true).is_some());
        let changing = title_memory_remapping();
        title_memory_unmapping(at, BLOCK);
        assert!(writes(at, at + BLOCK, true).is_some());
        {
            let g = guards();
            assert!(!g.protected.contains(at / BLOCK) && !g.clean.contains(at / BLOCK));
        }
        assert!(!published(at, at + BLOCK));
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
        drop(changing);
        assert!(!guards().left_alone(at / BLOCK));
    }

    /// Memory at an address where blocks were guarded or absent is not
    /// taken for them: code stays code, private memory is not guarded.
    #[test]
    fn other_memory_at_a_guarded_address_keeps_its_protection() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let p = placeholder(3);
        // SAFETY: a section's block in place of the first placeholder.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                p as *const _,
                0,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, p);
        // One block guarded, two absent.
        assert_eq!(guard(p, p + 3 * BLOCK).map(|w| w.len()), Some(3));
        // Not told of what comes: the view goes, code is there; and private
        // memory in the holes.
        // SAFETY: our view.
        assert_ne!(unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) }, 0);
        private_at(p, PAGE_EXECUTE_READ);
        private_at(p + BLOCK, PAGE_READWRITE);
        private_at(p + 2 * BLOCK, PAGE_EXECUTE_READWRITE);
        // (The runtime's allocations it tells of, or the holes stay known.)
        title_memory_allocated(p + BLOCK, 2 * BLOCK);
        let as_made = || {
            assert_eq!(protection(p), PAGE_EXECUTE_READ);
            assert_eq!(protection(p + BLOCK), PAGE_READWRITE);
            assert_eq!(protection(p + 2 * BLOCK), PAGE_EXECUTE_READWRITE);
        };
        let holes = [p / PAGE + 1, p / PAGE + 2];
        for _ in 0..2 {
            let written = guard(p, p + 3 * BLOCK).expect("as a view");
            assert!(holes.iter().all(|page| written.contains(page)), "copied every time");
            as_made();
            let g = guards();
            assert!(holes.iter().all(|&block| !g.held.contains(block) && !g.absent.contains(block)));
        }
        writing(p, BLOCK);
        as_made();
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our allocations.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// Memory the title frees leaves no note of its blocks, whether it names
    /// its length or the allocation.
    #[test]
    fn freed_memory_leaves_no_notes() {
        let p = placeholder(3);
        let noted = |block: usize| {
            let g = guards();
            let block = p / BLOCK + block;
            g.protected.contains(block) || g.clean.contains(block) || g.absent.contains(block)
        };
        assert!(guard(p, p + 3 * BLOCK).is_some());
        assert!(noted(0) && noted(1) && noted(2));
        // The middle allocation.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(0) && !noted(1) && noted(2));
        title_memory_freed(p, BLOCK);
        assert!(!noted(0) && noted(2));
        // Nothing noted there: nothing to do, and nothing beside it.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(2));
        title_memory_freed(p + 2 * BLOCK, 0);
        assert!(!noted(2));
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A write between another thread's asking about a range and the second
    /// part of a submission's one asking is later than what that thread
    /// copied.
    #[test]
    fn the_rest_of_the_one_asking_has_a_number_of_its_own() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // One range: `ask_ahead` leaves it.
        let ranges = [(p, p + 4 * PAGE)];
        ask_ahead(&ranges);
        let (copied, _) = writes(p, p + 4 * PAGE, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_once(&ranges);
        let last = journal().written.get(p / PAGE + 1);
        ask_once_end();
        assert!(last.is_some_and(|last| last > copied), "{last:?} is not after {copied}");
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The runtime maps a view and then tells us; a copy's refresh on another
    /// thread can guard it in between. Told, it is the title's to write: a
    /// block left read-only and forgotten would be an access violation in
    /// title code.
    #[test]
    fn a_block_guarded_before_we_were_told_of_its_view_can_be_written() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write; the
        // view holds it.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
            CloseHandle(section);
            view
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        // The refresh, then the runtime's word.
        assert!(guard(at, at + 2 * BLOCK).is_some());
        assert!(!writable(at) && !writable(at + BLOCK));
        title_memory_remapped(at, 2 * BLOCK);
        assert!(writable(at) && writable(at + BLOCK));
        // SAFETY: inside the view; a fault would end the process.
        unsafe { ((at + 8) as *mut u8).write_volatile(1) };
        // Looked at again as new, and guarded again.
        assert_eq!(
            guard(at, at + 2 * BLOCK),
            Some((at / PAGE..at / PAGE + 2).collect())
        );
        assert!(!writable(at));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    use super::test_books::{IN_BOOKS, books};

    /// A view the runtime keeps in its books alone (`PORTSIDE_SOFT_VIEWS`): a
    /// placeholder to the host. It is guarded in the books, on its own and
    /// as another view of a guarded page, so that both it and that view come
    /// clean; a write told of at it, or through the other view, is reported
    /// at both; and made a view of the host's, it and the other view count
    /// as written, and it is guarded as any view from then on.
    #[test]
    fn a_view_in_the_books_alone_is_guarded_there() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
            MapViewOfFile, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const SIZE: usize = 2 * BLOCK;
        books();
        // SAFETY: a fresh placeholder of two blocks, and a pagefile section
        // of two with one view of the host's.
        let (soft, section, real) = unsafe {
            let soft = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(soft, 0);
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, SIZE as u32, std::ptr::null());
            assert!(!section.is_null());
            let real = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
            assert_ne!(real, 0);
            (soft, section, real)
        };
        // As the runtime tells of them: the one in the books first known as
        // such, then told of as mapped.
        IN_BOOKS.lock().unwrap().push((soft, SIZE, 0));
        title_memory_remapped(soft, SIZE);
        crate::inplace::title_memory_view(soft, SIZE, section as usize, 0);
        title_memory_remapped(real, SIZE);
        crate::inplace::title_memory_view(real, SIZE, section as usize, 0);
        let blocks = |at: usize| vec![at / BLOCK, at / BLOCK + 1];
        let block = |at: usize, k: usize| vec![at / BLOCK + k];
        let none = Some(Vec::new());
        // Guarded in the books: told once, then clean, with the host never
        // asked to protect the placeholder (which it refuses).
        assert_eq!(guard(soft, soft + SIZE), Some(blocks(soft)));
        assert_eq!(guard(soft, soft + SIZE), none);
        assert!(guards().absent.range(soft / BLOCK..soft / BLOCK + 2).next().is_none(), "there, as far as the title goes");
        // The view of the host's comes clean beside it.
        assert_eq!(guard(real, real + SIZE), Some(blocks(real)));
        assert_eq!(guard(real, real + SIZE), none);
        assert_eq!(guard(soft, soft + SIZE), none);
        assert!(!writable(real));
        // A write through the view of the host's: reported at both.
        // SAFETY: the view, read-write once the handler has opened it.
        unsafe { ((real + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 1)));
        assert_eq!(guard(real, real + SIZE), Some(block(real, 1)));
        assert_eq!(guard(soft, soft + SIZE), none);
        assert_eq!(guard(real, real + SIZE), none);
        // A write the runtime tells of at the view in its books (bytes
        // DirectStorage put into the pages): reported at both.
        writing(soft, BLOCK);
        assert_eq!(guard(real, real + SIZE), Some(block(real, 0)));
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 0)));
        assert_eq!(guard(real, real + SIZE), none);
        assert_eq!(guard(soft, soft + SIZE), none);
        // The title's CPU touched it: the runtime maps it, read-write, and
        // tells. Both views count as written, whatever was written.
        // SAFETY: the placeholder takes a view of the section.
        let view = unsafe {
            MapViewOfFile3(section, GetCurrentProcess(), soft as *const _, 0, SIZE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0)
        };
        assert_eq!(view.Value as usize, soft);
        IN_BOOKS.lock().unwrap().retain(|view| view.0 != soft);
        title_memory_made_real(soft, SIZE);
        assert!(writable(soft));
        assert_eq!(guard(real, real + SIZE), Some(blocks(real)));
        assert_eq!(guard(soft, soft + SIZE), Some(blocks(soft)));
        assert_eq!(guard(real, real + SIZE), none);
        // A view as any other now: read-only by our hand, and a write
        // through it faults and is reported at both.
        assert!(!writable(soft));
        // SAFETY: the view, read-write once the handler has opened it.
        unsafe { ((soft + 8) as *mut u8).write_volatile(2) };
        assert_eq!(guard(real, real + SIZE), Some(block(real, 0)));
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 0)));
        // SAFETY: the bytes went into the section's page.
        assert_eq!(unsafe { ((real + 8) as *const u8).read_volatile() }, 2);
        for at in [soft, real] {
            title_memory_remapped(at, SIZE);
            // SAFETY: our views.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ }) };
        }
        // SAFETY: the section's last reference.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(section) };
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A write opens the view it goes through and no other: the others stay
    /// read-only, are told as written, and take writes of their own.
    #[test]
    fn a_write_opens_the_view_it_goes_through() {
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(writable(two) && !writable(one));
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert!(writable(two) && writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        // Written at the view that was left as it was, after the other.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "not clean, though never opened");
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // Of a page that was told at one view, a kernel write to the other
        // finds it open.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(!writable(one));
        writing(one, 8);
        assert!(writable(one));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block the title has just written is not made read-only, and is told
    /// as written at each asking, at every view of it, until it has rested.
    #[test]
    fn a_block_just_written_rests() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        let rests = |rests: bool| REST_IN_TEST.set(std::time::Duration::from_secs(if rests { 3600 } else { 0 }));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        rests(true);
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "nothing written: as it was");
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            assert!(writable(two), "no fault for the next write");
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK) && !published(one, one + BLOCK));
            unsafe { ((two + 8) as *mut u8).write(1) };
        }
        rests(false);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block written again soon after it rested ([`hot`]) rests longer: no
    /// fault for its writes meanwhile, told as written at each asking, at
    /// every view, and guarded again when that is over.
    #[test]
    fn a_block_written_again_and_again_rests_longer() {
        const KEEP: std::time::Duration = std::time::Duration::from_millis(300);
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        HOT_IN_TEST.set(KEEP);
        for view in [one, two, one, two] {
            assert!(writes(view, view + BLOCK, true).is_some());
        }
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // (Not opened lately as far as the guards know: another test's
        // memory may have been at the address.)
        guards().opened.remove(&(two / BLOCK));
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        // The first time: guarded again at the next asking (no rest here).
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert!(!writable(two));
        // Written again: it rests.
        unsafe { ((two + 8) as *mut u8).write(2) };
        for _ in 0..3 {
            assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "the other view is not clean while it rests");
            assert!(writable(two) && !writable(one), "no fault for the next write");
            unsafe { ((two + 8) as *mut u8).write(3) };
        }
        std::thread::sleep(KEEP + std::time::Duration::from_millis(50));
        HOT_IN_TEST.set(std::time::Duration::ZERO);
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What is put in beside a guard is told at every view, once, and the
    /// block stays read-only; until it has had its share.
    #[test]
    fn what_the_title_puts_in_beside_a_guard_is_told() {
        let (section, one, two) = two_views(BLOCK);
        crate::title_memory_section(section, BLOCK as u64, true);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        assert!(writes(one, one + BLOCK, true).is_some() && writes(two, two + BLOCK, true).is_some());
        put_count(one / BLOCK).store(0, std::sync::atomic::Ordering::Relaxed);
        let put = |byte: u8| loop {
            // SAFETY: a byte of the section's only page.
            let done = put_beside(one / BLOCK, 1, |delta| unsafe { ((one + 100).wrapping_add(delta) as *mut u8).write(byte) });
            // (Other tests hold changes of mapping.)
            if done != Beside::Cannot {
                return done;
            }
        };
        for round in 1..4 {
            assert_eq!(put(round), Beside::Done);
            // SAFETY: the view the title reads it by.
            assert_eq!(unsafe { ((two + 100) as *const u8).read_volatile() }, round);
            assert!(!writable(one) && !writable(two) && !published(one, one + BLOCK) && !published(two, two + BLOCK));
            for view in [two, one] {
                assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
                assert_eq!(guard(view, view + BLOCK), Some(Vec::new()));
            }
        }
        for _ in 0..crate::titlewrite::MOST {
            assert_eq!(put(9), Beside::Done);
        }
        assert_eq!(put(9), Beside::Full);
        // A refresh between gives it its share again.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(put(9), Beside::Done);
        // Opened by a fault, it is told by that.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        // SAFETY: a view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(put_beside(one / BLOCK, 1, |_| panic!("it is not guarded")), Beside::Cannot);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
        crate::title_memory_section_gone(section);
    }

    /// Stores that fault, and copies, as the title makes them: what is there
    /// after, the block's guard and what the next asking says.
    #[test]
    fn stores_and_copies_of_the_title_leave_the_guard() {
        use std::sync::atomic::{AtomicU32, Ordering};
        unsafe extern "system-unwind" fn real(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
            // SAFETY: by the caller.
            unsafe { std::ptr::copy(from, to, n) };
            to
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        crate::title_memory_section(section, SIZE as u64, true);
        let pages = |view: usize| vec![view / PAGE, view / PAGE + 1];
        assert_eq!(guard(one, one + SIZE), Some(pages(one)));
        assert_eq!(guard(two, two + SIZE), Some(pages(two)));
        let copy = crate::titlewrite::import("memcpy", real as *const () as usize);
        crate::titlewrite::ON_IN_TEST.set(true);
        let copy = if copy == real as *const () as usize {
            crate::titlewrite::copy_for_test(real as *const () as usize)
        } else {
            copy
        };
        // SAFETY: of that signature.
        let copy: unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8 = unsafe { std::mem::transmute(copy) };
        // No change of mapping meanwhile but the other tests' moments of it:
        // a store that meets one opens the block, as before.
        let mut kept = 0;
        let quiet = || {
            while title_memory_reading_now().is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        for round in 1..200u32 {
            quiet();
            // SAFETY (all): words of the view.
            unsafe { ((one + 64) as *mut u32).write_volatile(round) };
            let was = unsafe { AtomicU32::from_ptr((two + 64) as *mut u32) }.fetch_sub(1, Ordering::SeqCst);
            assert_eq!((was, unsafe { ((one + 64) as *const u32).read_volatile() }), (round, round - 1));
            let bytes = vec![round as u8; 3000 + round as usize];
            // Over the end of the first block.
            assert_eq!(unsafe { copy((one + BLOCK - 1000) as *mut u8, bytes.as_ptr(), bytes.len()) } as usize, one + BLOCK - 1000);
            let there = unsafe { std::slice::from_raw_parts((two + BLOCK - 1000) as *const u8, bytes.len()) };
            assert!(there == bytes && unsafe { ((two + BLOCK + 2000 + round as usize) as *const u8).read_volatile() } != round as u8);
            kept += usize::from(!writable(one) && !writable(two));
            for view in [one, two] {
                assert_eq!(guard(view, view + SIZE), Some(pages(view)), "round {round}");
                assert_eq!(guard(view, view + SIZE), Some(Vec::new()), "round {round}");
            }
        }
        assert!(kept > 10, "the guard stayed {kept} times: {:?}", crate::titlewrite::DONE);
        // What is there already is not written: nothing to tell.
        for k in 0..10 {
            // SAFETY (all): as above.
            unsafe { ((one + 64) as *mut u32).write_volatile(198) };
            let same = unsafe { std::slice::from_raw_parts((one + BLOCK - 900) as *const u8, 1500) }.to_vec();
            unsafe { copy((one + BLOCK - 900) as *mut u8, same.as_ptr(), same.len()) };
            assert!(!writable(one) && !writable(two), "{k}");
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        // Many stores to a block: it is opened.
        quiet();
        for k in 0..20 {
            unsafe { ((one + 128 + k * 4) as *mut u32).write_volatile(7) };
        }
        assert!(writable(one));
        crate::titlewrite::ON_IN_TEST.set(false);
        drop_views(section, &[one, two], SIZE);
        crate::title_memory_section_gone(section);
    }

    /// Of a page taken before, what is taken again is the kernel's pages
    /// written since; where they are not known, all of it.
    #[test]
    fn what_is_taken_again_is_what_was_written() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let write = |at: usize| {
            // SAFETY: committed pages of ours.
            unsafe { ((p + at) as *mut u8).write_volatile(1) }
        };
        let tracked = track(p, 4 * PAGE, false).expect("watched");
        // (Other tests' memory was here.)
        (0..4).for_each(|page| write(page * PAGE + 5));
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)], "never taken");
        assert!(tracked.take(p, p + 4 * PAGE).is_empty());
        write(PAGE + 5000);
        write(PAGE + 8192);
        write(PAGE + 65535);
        write(2 * PAGE);
        assert_eq!(
            tracked.take(p, p + 4 * PAGE),
            [(p + PAGE + 4096, p + PAGE + 3 * 4096), (p + 2 * PAGE - 4096, p + 2 * PAGE + 4096)]
        );
        write(2 * PAGE + 70);
        // Two askings' writes are in what is taken after both.
        assert!(writes(p, p + 4 * PAGE, false).is_some());
        write(2 * PAGE + 9000);
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p + 2 * PAGE, p + 2 * PAGE + 4096), (p + 2 * PAGE + 8192, p + 2 * PAGE + 12288)]);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The frames pages were last landed in.
    #[test]
    fn landed_pages_are_known_by_their_frame() {
        static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);
        let landed = &LANDED;
        for page in [0, 5, Landed::PAGES - 1, Landed::PAGES, 7 * Landed::PAGES + 3] {
            assert!(!landed.since(page, 0, 100));
            landed.note(page, 100);
            assert!(landed.since(page, 100, 100) && landed.since(page, 0, 100) && landed.since(page, 90, 110));
            assert!(!landed.since(page, 101, 110));
            landed.note(page, 0x1_0000_0005);
            assert!(landed.since(page, 0x1_0000_0000, 0x1_0000_0007) && !landed.since(page, 0x1_0000_0006, 0x1_0000_0007));
            assert!(!landed.since(page + 1, 0, 0x1_0000_0007));
        }
        landed.note(usize::MAX / 4096, 1);
        assert!(!landed.since(usize::MAX / 4096, 0, 1));
    }

    /// The set of blocks against another of the same.
    #[test]
    fn blocks_are_a_set() {
        let (mut set, mut other) = (Blocks::new(), BTreeSet::new());
        let mut seed = 1u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for round in 0..40_000 {
            // About the ends of pieces and words.
            let block = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
            if next(3) == 0 {
                assert_eq!(set.remove(block), other.remove(&block));
            } else {
                assert_eq!(set.insert(block), other.insert(block));
            }
            assert_eq!(set.contains(block), other.contains(&block));
            if round % 64 == 0 {
                let a = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
                let b = a + [next(10), next(300), 2 * Blocks::IN_PIECE + next(100)][next(3)];
                assert!(set.range(a..b).eq(other.range(a..b).copied()), "{a}..{b}");
                assert!(set.range(a..).eq(other.range(a..).copied()) && set.range(..).eq(other.iter().copied()));
                assert!(set.range(a..=b).eq(other.range(a..=b).copied()));
                assert_eq!(set.len(), other.len());
            }
        }
        assert_eq!(set.range(5..usize::MAX).next(), other.range(5..).next().copied());
    }

    /// What is known of a block by its bit is so at every view of its page:
    /// the write through one takes the bits of all.
    #[test]
    fn bits_go_at_every_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let ask = |at: usize| writes(at, at + SIZE, true).expect("a view");
        for at in [one, two, one, two] {
            ask(at);
        }
        assert!(published(one, one + SIZE) && published(two, two + SIZE));
        let (before, _) = ask(two);
        // SAFETY: the first view, opened by the handler.
        unsafe { ((one + BLOCK + 8) as *mut u8).write(1) };
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK), "the other block is as it was");
        assert!(!published(one + BLOCK, one + SIZE) && !published(two + BLOCK, two + SIZE));
        let told = |at: usize| ask(at).1.iter().find(|w| w.0 == (at + BLOCK) / PAGE).map_or(0, |w| w.1);
        assert!(told(two) > before && told(one) > before);
        drop_views(section, &[one, two], SIZE);
    }

    /// While the kernel writes through one view, the same page at another
    /// is told as written at every asking, and the first is not guarded.
    #[test]
    fn what_the_kernel_writes_through_is_not_guarded_for_another_view() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        let writing = kernel_writing(two, 100);
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]), "the kernel may be writing it");
            assert!(writable(two));
        }
        assert!(!written_since_taken(one, 8), "by whom is not known");
        drop(writing);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // SAFETY: opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What shaders wrote, put in past the guards and told at one view, is
    /// told at the others, whose copies have not got it; and so is what we
    /// wrote while a submission's one asking stands.
    #[test]
    fn what_is_put_in_beside_the_guards_is_told_at_every_view() {
        let (section, one, two) = two_views(BLOCK);
        writes(two, two + BLOCK, true).expect("a view");
        let (before, _) = writes(two, two + BLOCK, true).expect("a view");
        assert!(published(two, two + BLOCK));
        landed_beside(&[one / 4096 + 3], &[(one + 3 * 4096, 16)]);
        let (_, told) = writes(two, two + BLOCK, true).expect("a view");
        assert!(told.iter().any(|w| w.0 == two / PAGE && w.1 > before), "{told:?} after {before}");
        assert!(landed_lately(two + 3 * 4096, 16, 1) && !landed_lately(two + 4 * 4096, 16, 1));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A view is cut in two by the runtime: until that is done, its pages
    /// count as written wherever else they are shown.
    #[test]
    fn a_view_being_split_leaves_its_pages_unguarded_elsewhere() {
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
        assert_eq!(guard(one, one + SIZE), Some(pages.clone()));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        let changing = title_memory_remapping();
        title_memory_splitting(two, SIZE);
        title_memory_unmapping(two, SIZE);
        for _ in 0..2 {
            assert_eq!(guard(one, one + SIZE), Some(pages.clone()), "written through the part that stays");
        }
        // The first and last page stay mapped.
        for k in [0, 2] {
            title_memory_remapped(two + k * BLOCK, BLOCK);
            crate::inplace::title_memory_view(two + k * BLOCK, BLOCK, section, (k * BLOCK) as u64);
        }
        drop(changing);
        assert_eq!(guard(one, one + SIZE), Some(pages));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert!(!writable(two) && writable(two + BLOCK) && !writable(two + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }

    /// The tests above whose writes fault, with faults that take no lock
    /// (`PORTSIDE_FAULT_UNLOCKED`): every asking says what it said. (Not
    /// `what_the_kernel_writes_through_is_not_guarded_for_another_view` nor
    /// `a_range_that_begins_in_an_unmapped_block_is_guarded`: run this late,
    /// while the tests of many askers change mappings, their first asking
    /// meets another test's change at an address used again now and then:
    /// 4 and 1 of 100 runs failed so, and with every fault under the lock
    /// 2 and 0.)
    #[test]
    fn faults_that_take_no_lock_tell_the_same() {
        UNLOCKED_IN_TEST.set(true);
        a_write_through_another_view_is_reported_at_the_guarded_one();
        a_write_is_reported_at_every_checked_view();
        a_write_opens_the_view_it_goes_through();
        a_block_just_written_rests();
        what_the_title_puts_in_beside_a_guard_is_told();
        stores_and_copies_of_the_title_leave_the_guard();
        bits_go_at_every_view();
        a_page_of_many_views_is_guarded_one_view_at_a_time();
        UNLOCKED_IN_TEST.set(false);
    }

    /// A fault that takes no lock opens the view it came through, and tells
    /// the page's other views as written: by their bits at once, and at
    /// every asking until the next holder of the guards' lock has settled
    /// it, which leaves no bit of it behind. Neither view is guarded again
    /// before that.
    #[test]
    fn a_fault_that_takes_no_lock_is_settled_by_the_next_holder() {
        let (section, one, two) = two_views(BLOCK);
        let block = |view: usize| view / BLOCK;
        for view in [one, two, one, two] {
            assert!(writes(view, view + BLOCK, true).is_some());
        }
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK));
        UNLOCKED_IN_TEST.set(true);
        // SAFETY: a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        UNLOCKED_IN_TEST.set(false);
        assert!(writable(two) && !writable(one));
        assert!(!published(one, one + BLOCK) && !published(two, two + BLOCK));
        {
            // Settled by whoever took the lock first: this, or another
            // test's thread.
            let g = guards();
            assert!(!unsettled(block(one), block(one) + 1) && !unsettled(block(two), block(two) + 1));
            assert!(!g.protected.contains(block(two)) && !g.clean.contains(block(two)) && !g.clean.contains(block(one)));
            assert!(g.protected.contains(block(one)) && !PROTECTED.any(block(two), block(two) + 1));
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What the holders of the lock do with a block a fault is opening
    /// without it, before that is settled: it is told as written and left as
    /// it is, and another view of its page is not counted read-only for it,
    /// nor noted clean or published. Settled, all is as after a fault.
    #[test]
    fn an_unsettled_block_is_told_and_left_alone() {
        use std::sync::atomic::Ordering::SeqCst;
        let (section, one, two) = two_views(BLOCK);
        let block = |view: usize| view / BLOCK;
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        // As the fault does it, up to where it changes the protection.
        assert!(!OPENING.swap_on(block(two)));
        for view in [one, two] {
            BESIDE.set(block(view));
            PUBLISHED.clear(block(view));
        }
        TOLD.set(block(one));
        for _ in 0..2 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
            assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
            assert!(writes(one, one + BLOCK, true).is_some() && !published(one, one + BLOCK));
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK));
            assert!(!writable(two) && !writable(one), "nothing changed");
        }
        assert!(!protect_alias(&mut guards(), block(two)), "being opened: no guard for another view");
        // The rest of the fault: the view is writable, and the next holder of
        // the lock settles it.
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe { windows_sys::Win32::System::Memory::VirtualProtect(two as *const _, BLOCK, PAGE_READWRITE, &mut old) };
        {
            let mut opened = OPENED.lock().unwrap();
            opened.push(Opened { block: block(two), at: std::time::Instant::now(), others: vec![block(one)], hot: None });
            TO_SETTLE.store(opened.len(), SeqCst);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert!(!unsettled(block(one), block(one) + 1) && !unsettled(block(two), block(two) + 1));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// Threads write the same guarded blocks at once, through both views of
    /// their pages, most with faults that take no lock: one opens a block, the
    /// others go on behind it, and the asking at each view after the writes
    /// tells them.
    #[test]
    fn faults_at_once_on_one_block_all_go_on() {
        const THREADS: usize = 8;
        const ROUNDS: usize = 100;
        let (section, one, two) = two_views(2 * BLOCK);
        let barrier = std::sync::Barrier::new(THREADS + 1);
        let mut missed = None;
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let barrier = &barrier;
                s.spawn(move || {
                    UNLOCKED_IN_TEST.set(t % 4 != 3);
                    for round in 0..ROUNDS {
                        barrier.wait();
                        let view = if (round + t) % 3 == 0 { two } else { one };
                        // SAFETY: a word of a view, this thread's own.
                        unsafe { ((view + round % 2 * BLOCK + t * 8) as *mut u64).write_volatile(round as u64) };
                        barrier.wait();
                    }
                });
            }
            let mut last = [[0u64; 2]; 2];
            for round in 0..ROUNDS {
                barrier.wait();
                barrier.wait();
                let k = round % 2;
                for (v, view) in [one, two].into_iter().enumerate() {
                    let (now, written) = writes(view, view + 2 * BLOCK, true).expect("a view");
                    let number = written.iter().find(|w| w.0 == view / PAGE + k).map_or(0, |w| w.1);
                    // (Not asserted here: the writers would wait at the
                    // barrier for good.)
                    if number <= last[v][k] && missed.is_none() {
                        missed = Some(format!("round {round}, view {v}: {number} is not after {}", last[v][k]));
                    }
                    last[v] = [now; 2];
                }
            }
        });
        assert_eq!(missed, None);
        drop_views(section, &[one, two], 2 * BLOCK);
    }

    /// `ask_once` overlaps `GetWriteWatch` and `guard_many_with`, records both
    /// dirty write-watched and dirty view pages in `JOURNAL`, bumps
    /// `journal_watermark()`, and preserves `any_guarded()` across coalesced
    /// alias protection and multi-block `unguard`.
    #[test]
    fn journal_watermark_and_parallel_ask_once_track_watched_and_views() {
        const SIZE: usize = 4 * BLOCK;
        // SAFETY: a fresh write-watched allocation, freed before returning.
        let ww = unsafe {
            VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(ww, 0);
        let (section, view_a, view_b) = two_views(SIZE);

        // Prime both spans so `view_a` and its 4-block alias `view_b` are guarded.
        let (base_ww, _) = writes(ww, ww + SIZE, false).expect("watched");
        let (base_view, _) = writes(view_a, view_a + SIZE, true).expect("view");
        let base_asking = base_ww.max(base_view);
        assert!(!any_guarded(ww, ww + SIZE));
        assert!(any_guarded(view_a, view_a + SIZE));
        assert!(any_guarded(view_b, view_b + SIZE));

        // Dirty one write-watched page and one view block.
        let wm0 = journal_watermark();
        // SAFETY: committed write-watched page and guarded view (opened by VEH).
        unsafe {
            ((ww + PAGE + 8) as *mut u8).write_volatile(0x5A);
            ((view_a + 2 * BLOCK + 8) as *mut u8).write_volatile(0xA5);
        }
        assert!(!any_guarded(view_a + 2 * BLOCK, view_a + 3 * BLOCK));
        assert!(any_guarded(view_a, view_a + BLOCK));

        // Single `ask_once` covering both kinds runs `GetWriteWatch` and `guard_many_with` concurrently.
        ask_once(&[(ww, ww + SIZE), (view_a, view_a + SIZE)]);
        let wm1 = journal_watermark();
        let (ww_noted, view_noted) = {
            let j = journal();
            (j.written.get(ww / PAGE + 1), j.written.get(view_a / PAGE + 2))
        };
        ask_once_end();
        assert!(wm1 > wm0, "dirty ask_once must bump journal_watermark ({wm0} -> {wm1})");
        assert!(ww_noted.is_some_and(|w| w > base_asking), "write-watched dirty page not noted: {ww_noted:?}");
        assert!(view_noted.is_some_and(|w| w > base_asking), "view dirty block not noted: {view_noted:?}");
        assert!(any_guarded(view_a + 2 * BLOCK, view_a + 3 * BLOCK), "re-guarded by ask_once");

        // `landed_beside` also bumps `journal_watermark()`.
        landed_beside(&[view_a / KERNEL_PAGE], &[(view_a, 16)]);
        let wm2 = journal_watermark();
        assert!(wm2 > wm1, "landed_beside must bump journal_watermark ({wm1} -> {wm2})");

        // Multi-block `writing` coalesces `unguard` across all 4 contiguous blocks.
        writing(view_a, SIZE);
        assert!(!any_guarded(view_a, view_a + SIZE));
        for k in 0..4 {
            assert!(writable(view_a + k * BLOCK), "block {k} should be writable after coalesced unguard");
        }

        drop_views(section, &[view_a, view_b], SIZE);
        title_memory_freed(ww, SIZE);
        // SAFETY: our write-watched allocation.
        unsafe { VirtualFree(ww as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}

#[cfg(test)]
mod many_askers_tests {
    use super::{PAGE, writes};
    use windows_sys::Win32::System::Memory::*;

    /// Threads that write pages and ask about overlapping ranges at the same
    /// time: whoever wrote a page before asking is told of that write (by
    /// its own asking or by one that took the kernel's answer before it).
    #[test]
    fn no_write_is_lost_between_askers() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..4000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same of view memory, which is guarded: what its bits answer
    /// misses no write either, however often blocks are opened and guarded
    /// again between.
    #[test]
    fn no_write_to_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(0, 0);
    }

    /// The same with blocks that rest after a write ([`super::rest`]).
    #[test]
    fn no_write_to_resting_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(50, 0);
        writes_to_views_are_not_lost::<3>(50, 0);
    }

    /// The same of pages shown at three addresses, each of which has copies
    /// of its own: a write through any of them, or put past the guards, is
    /// told at all. A fourth view comes and goes meanwhile, and is written
    /// too. (The first assertion fails within a few rounds if a guard holds
    /// for one address only, `PORTSIDE_VIEW_GUARD=0`.)
    #[test]
    fn no_write_through_another_view_is_lost_between_askers() {
        writes_to_views_are_not_lost::<3>(0, 0);
    }

    /// The same with write faults that take no lock (`PORTSIDE_FAULT_UNLOCKED`):
    /// on every thread, and on half of them while the others take it, of one
    /// view and of three, resting and not.
    #[test]
    fn no_write_is_lost_when_faults_take_no_lock() {
        const ALL: u32 = u32::MAX;
        const HALF: u32 = 0x5555_5555;
        writes_to_views_are_not_lost::<1>(0, ALL);
        writes_to_views_are_not_lost::<3>(0, ALL);
        writes_to_views_are_not_lost::<3>(0, HALF);
        writes_to_views_are_not_lost::<1>(50, HALF);
        writes_to_views_are_not_lost::<3>(50, ALL);
    }

    /// `unlocked`: a bit for each writing thread whose faults take no lock;
    /// the one that maps a view and writes it has the top bit.
    fn writes_to_views_are_not_lost<const VIEWS: usize>(rest: u64, unlocked: u32) {
        let rest = std::time::Duration::from_micros(rest);
        const PAGES: usize = 12;
        const THREADS: usize = 8;
        // SAFETY: views of a section of our own.
        let (section, all): (usize, [usize; VIEWS]) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (PAGES * PAGE) as u32,
                std::ptr::null(),
            );
            crate::title_memory_section(section as usize, (PAGES * PAGE) as u64, true);
            let all = std::array::from_fn(|_| {
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
                assert!(at != 0 && at.is_multiple_of(PAGE));
                super::title_memory_remapped(at, PAGES * PAGE);
                crate::title_memory_view(at, PAGES * PAGE, section as usize, 0);
                at
            });
            (section as usize, all)
        };
        let by_bits = std::sync::atomic::AtomicUsize::new(0);
        let past = std::sync::atomic::AtomicUsize::new(0);
        let title_beside = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            if VIEWS > 1 {
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::UNLOCKED_IN_TEST.set(unlocked >> 31 != 0);
                    let mut last = [0u64; VIEWS];
                    for round in 0..300usize {
                        let (page, asked) = (round * 5 % PAGES, round % VIEWS);
                        // SAFETY (all): a view of one page of the section,
                        // this thread's alone.
                        let one = unsafe {
                            MapViewOfFile(section as _, FILE_MAP_WRITE, 0, (page * PAGE) as u32, PAGE).Value as usize
                        };
                        assert_ne!(one, 0);
                        super::title_memory_remapped(one, PAGE);
                        crate::title_memory_view(one, PAGE, section, (page * PAGE) as u64);
                        unsafe { ((one + THREADS * 8) as *mut u64).write_volatile(round as u64) };
                        let (now, written) =
                            writes(all[asked] + page * PAGE, all[asked] + (page + 1) * PAGE, true).expect("a view");
                        let number = written.first().map_or(0, |w| w.1);
                        assert!(number > last[asked], "page {page}, through a new view: {number} is not after {}", last[asked]);
                        last[asked] = now.max(last[asked]);
                        {
                            let _changing = super::title_memory_remapping();
                            super::title_memory_unmapping(one, PAGE);
                            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: one as *mut _ }) };
                        }
                        last = [last[asked]; VIEWS];
                    }
                });
            }
            for t in 0..THREADS {
                let (by_bits, past, title_beside) = (&by_bits, &past, &title_beside);
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::UNLOCKED_IN_TEST.set(unlocked >> t & 1 != 0);
                    let mut last = [[0u64; PAGES]; VIEWS];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..500 {
                        let page = next(PAGES);
                        let from = page - next(page.min(3) + 1);
                        let to = page + 1 + next((PAGES - page).min(3));
                        // Written through one view, asked about at another.
                        let (through, asked) = (all[next(VIEWS)], next(VIEWS));
                        #[allow(unused_assignments)]
                        let mut how = 0;
                        let (at, last) = (all[asked], &mut last[asked]);
                        if next(4) != 0 {
                            // As in the test above, or after a word of ours,
                            // or past the guard.
                            let word = through + page * PAGE + t * 8;
                            // SAFETY (both): as above.
                            // (Waited for: other tests hold changes of mapping.)
                            // (Some as a copy of the title's, or a store of it, does.)
                            if next(3) == 0
                                && super::put_beside(word / PAGE, 1, |delta| unsafe {
                                    (word.wrapping_add(delta) as *mut u64).write_volatile(3);
                                }) == super::Beside::Done
                            {
                                title_beside.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                                let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                                assert!(number > last[page], "page {page}, beside: {number} is not after {}", last[page]);
                                for l in &mut last[from..to] {
                                    *l = now;
                                }
                                continue;
                            }
                            let reading = (next(3) == 0).then(super::title_memory_reading);
                            how = usize::from(reading.is_some());
                            let beside = reading.as_ref().and_then(|_| crate::inplace::beside(word, 8));
                            if let Some(to) = beside {
                                unsafe { (to as *mut u64).write_volatile(2) };
                                super::landed_beside(&[word / 4096], &[(word, 8)]);
                                past.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                assert_eq!(unsafe { (word as *const u64).read_volatile() }, 2, "put elsewhere");
                            } else {
                                how += 2;
                                if next(4) == 0 {
                                    super::writing(word, 8);
                                    how += 4;
                                }
                                unsafe { (word as *mut u64).write_volatile(1) };
                            }
                        } else {
                            // Nothing written: what is asked counts as before.
                            by_bits.fetch_add(
                                usize::from(super::published(at + from * PAGE, at + to * PAGE)),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let (now, _) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                            continue;
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "{VIEWS} views, page {page}, through {:x} ({how}), asked at {:x}: {number} is not after {}",
                            through / PAGE + page,
                            at / PAGE + page,
                            last[page]
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        assert!(past.into_inner() > 0, "nothing was put past the guards");
        assert!(title_beside.into_inner() > 0, "nothing of the title's was put in beside the guards");
        // (The view stays: at its address other tests' memory would be told
        // of these writes.)
    }

    /// A range of a placeholder with views in it is known whole, its holes
    /// among it, until something is mapped into one, unmapped from it or
    /// allocated there. A hole that is no placeholder's is asked about.
    #[test]
    fn holes_are_known_until_the_runtime_tells() {
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 8;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section)
        };
        let map = |block: usize| unsafe {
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
            super::title_memory_remapped(to, PAGE);
        };
        map(1);
        map(5);
        assert!(super::placeholder(at / PAGE) && super::placeholder(at / PAGE + 7) && !super::placeholder(at / PAGE + 5));
        let end = at + BLOCKS * PAGE;
        let ask = |since: u64| -> (u64, Vec<usize>) {
            let (now, written) = writes(at, end, true).expect("a view");
            (now, written.into_iter().filter(|w| w.1 > since).map(|w| w.0 - at / PAGE).collect())
        };
        let (first, all) = ask(0);
        assert_eq!(all, (0..BLOCKS).collect::<Vec<_>>());
        assert!(super::published(at, end), "with its holes");
        // Written; mapped into; unmapped.
        unsafe { ((at + 5 * PAGE) as *mut u8).write_volatile(1) };
        assert!(!super::published(at, end));
        let (second, all) = ask(first);
        assert_eq!(all, [5]);
        map(2);
        assert!(!super::published(at, end));
        let (third, all) = ask(second);
        assert_eq!(all, [2]);
        unsafe { ((at + 2 * PAGE) as *mut u8).write_volatile(1) };
        let (fourth, all) = ask(third);
        assert_eq!(all, [2]);
        super::title_memory_unmapping(at + 5 * PAGE, PAGE);
        unsafe {
            let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + 5 * PAGE) as *mut _ };
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
        }
        let (fifth, all) = ask(fourth);
        assert_eq!(all, [5]);
        assert!(super::published(at, end));
        // Told of memory there, though there is none: asked about again.
        super::title_memory_allocated(at, PAGE);
        assert!(!super::published(at, end));
        let (_, all) = ask(fifth);
        assert_eq!(all, []);
        // A reservation of the ordinary kind is no placeholder.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(!super::placeholder(plain / PAGE));
        super::look_at_holes();
        assert!(!super::published(at, end), "block 0 stays asked about");
        assert!(super::published(at + PAGE, end), "the others are as they were");
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// Pages mapped into a placeholder, written and unmapped again, each by a
    /// thread of its own as the runtime does it, while others ask about all
    /// of it: what was written, and that a page came or went, is told to
    /// whoever asks after it, and blocks are known by their bits meanwhile.
    #[test]
    fn no_mapping_is_lost_between_askers() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 12;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            for block in 0..BLOCKS - 1 {
                VirtualFree((at + block * PAGE) as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            }
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section as usize)
        };
        let end = at + BLOCKS * PAGE;
        let (stop, by_bits) = (AtomicBool::new(false), AtomicUsize::new(0));
        let number = |written: &[(usize, u64)], block: usize| written.iter().find(|w| w.0 == at / PAGE + block).map_or(0, |w| w.1);
        std::thread::scope(|s| {
            let mappers: Vec<_> = (0..4usize)
                .map(|t| {
                    let number = &number;
                    s.spawn(move || {
                        for round in 0..120 {
                            let block = t * 3 + round % 3;
                            let to = at + block * PAGE;
                            let (before, _) = writes(at, end, true).expect("a view");
                            unsafe {
                                let view = MapViewOfFile3(
                                    section as _,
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
                                super::title_memory_remapped(to, PAGE);
                                (to as *mut u8).write_volatile(round as u8);
                            }
                            let (mapped, written) = writes(at, end, true).expect("a view");
                            assert!(number(&written, block) > before, "mapped and written: not told");
                            unsafe { ((to + 9) as *mut u8).write_volatile(round as u8) };
                            let (again, written) = writes(to, to + PAGE, true).expect("a view");
                            assert!(number(&written, block) > mapped, "written again: not told");
                            super::title_memory_unmapping(to, PAGE);
                            unsafe {
                                let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: to as *mut _ };
                                assert_ne!(UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER), 0);
                            }
                            let _ = again;
                        }
                    })
                })
                .collect();
            for t in 0..3usize {
                let (stop, by_bits) = (&stop, &by_bits);
                s.spawn(move || {
                    let mut k = t;
                    while !stop.load(Ordering::Relaxed) {
                        k = (k * 5 + 3) % 64;
                        let (from, to) = (at + k % 6 * PAGE, end - k / 8 % 5 * PAGE);
                        by_bits.fetch_add(usize::from(super::published(from, to)), Ordering::Relaxed);
                        assert!(writes(from, to, true).is_some());
                    }
                });
            }
            let failed = mappers.into_iter().map(|m| m.join()).filter(Result::is_err).count();
            stop.store(true, Ordering::Relaxed);
            assert_eq!(failed, 0);
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        // All unmapped: known whole, and nothing but holes.
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end));
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// The two tests around, with write faults that take no lock.
    #[test]
    fn bits_and_holes_with_faults_that_take_no_lock() {
        super::UNLOCKED_IN_TEST.set(true);
        bits_go_with_the_guard();
        holes_are_known_until_the_runtime_tells();
        super::UNLOCKED_IN_TEST.set(false);
    }

    /// A block's bit goes with everything that makes it the title's to write,
    /// or forgets it.
    #[test]
    fn bits_go_with_the_guard() {
        // SAFETY: a view of a section of our own, which stays.
        let at = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * PAGE) as u32, std::ptr::null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        let end = at + 2 * PAGE;
        let takes: [&dyn Fn(); 4] = [
            &|| super::title_memory_remapped(at, PAGE),
            // SAFETY: the view.
            &|| unsafe { ((at + 8) as *mut u8).write_volatile(1) },
            &|| super::writing(at, 1),
            // (Told again, as of a view mapped there next: it is read-only.)
            &|| {
                super::title_memory_unmapping(at, PAGE);
                assert!(!super::published(at, end), "forgotten");
                super::title_memory_remapped(at, PAGE);
                let mut old = 0;
                // SAFETY: the view.
                unsafe { VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) };
            },
        ];
        for (i, take) in takes.iter().enumerate() {
            writes(at, end, true).expect("a view");
            assert!(super::published(at, end), "{i}");
            take();
            assert!(!super::published(at, end), "{i}");
            assert!(super::published(at + PAGE, end), "{i}: the other block");
        }
        super::title_memory_unmapping(at, 2 * PAGE);
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn bits_of_ranges() {
        static BITS: super::Bits = super::Bits::new();
        let blocks = [0usize, 1, 63, 64, 65, 127, 128, 200, 65535, 65536, 65537, 1 << 20, (1 << 31) - 1];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
        // Cleared by ranges, whatever lies beside them; to the end of all.
        BITS.clear_all(310, 400);
        assert!(!BITS.any(310, 400) && BITS.all(300, 310) && BITS.all(400, 511) && BITS.all(512, 700));
        BITS.clear_all(65535, 65536);
        assert!(!BITS.any(65535, 65536) && BITS.all(65536, 65538));
        BITS.clear_all(0, usize::MAX);
        assert!(!BITS.any(0, 1 << 31));
        assert!(!BITS.swap_on(70) && BITS.swap_on(70) && BITS.all(70, 71));
    }
}
