//! Steps of a submission that read title memory flights in the air may
//! still write, done on the card in the flights' order instead of on the
//! CPU after a wait for them (`VICTORY_CARD_STEPS`, see [`stage`]).

use std::sync::Arc;

use super::*;
use crate::shadow::Shadow;

/// The stage (`VICTORY_CARD_STEPS`; off by default): `1` constant buffers
/// of descriptor tables (`Step::Fill` with a slot of its own), `2` the
/// title's buffer copies (`Step::Copy`) too, with the steps of the same
/// submission that depend on them. Only with the relay's second stage
/// (`relay_exact`).
///
/// Why: eleven dispatches a frame (the skinning passes, in two early
/// submissions) write through a view of the title's whole 174 MB heap, at
/// places they read out of job records in buffers: no bound of what they
/// write is known before they ran (frame capture replay2: 17af15c4015cb4b6,
/// 55679a0547649d0b, 89d08e561897d4e5, fdd56d97a806bcca and three more,
/// all through one view at offset 5920 of the title's bindless table). The
/// title's ring of constants lies in the same heap. One constant buffer of
/// 480 bytes and one copy of 20 KiB a frame, at a new place of the ring
/// each time, waited for these passes to land: 25-30 ms of a 105 ms frame,
/// the submitting thread standing (run record-1; with `VICTORY_FILL_TITLE=1`
/// in run relaycopy-1 the copy alone took over the wait).
///
/// What is done: a list of ours goes to the card in front of the
/// submission's lists, in the same call. It copies the bytes read from the
/// host copy that the flights write into a buffer of ours, and from there
/// to the destination's host copy (a copy), or the fill's descriptor slot
/// is pointed at that buffer (a fill; the slot is the fill's alone, the
/// root signatures say such descriptors are volatile, and the list that
/// names it has not gone to the card).
///
/// Why that is the value the CPU would have read after the wait. After the
/// wait title memory holds, for every byte read, what the title wrote, or
/// what the last of the flights that wrote it wrote (the landings put it
/// there, in order). The host copy on the card holds the same when our list
/// runs: every flight that may write one of these bytes writes this same
/// host copy ([`holder`]: a write through another host copy, a read-back
/// or a value written behind a flight there, and the old wait is taken),
/// they are all ahead of our list on the queue, and the title's own bytes
/// are brought up to date by a refresh step of our list, which is prepared
/// like any other list's (also under flights' declared writes:
/// `stale_under_flights`, which settles if it cannot). Nothing of this
/// submission writes these bytes earlier than our list: the steps are done
/// in front of all its lists in either case, and among themselves in the
/// order they stand in wherever one depends on another: [`plan`] takes
/// every copy and fill of the submission that writes what a taken one
/// reads or writes, or reads what a taken one writes. Every draw that
/// reads a buffer view of the heap relies on the same refresh and the same
/// order; what is new is only that a constant buffer and a copy do too.
/// Where a page is not mapped the host copy may hold other bytes than the
/// CPU's copy would have left: refused.
///
/// For a copy's destination our list declares a shader write, exactly the
/// bytes copied, after a refresh of them: from there on it is what any
/// shader's write is. The relay compares, and puts what changed into title
/// memory before the title is told anything of this flight (its
/// bottom-of-pipe writes and fences come after, in order); CPU steps of
/// later submissions that read it find it declared and wait, or are done
/// here. Refused: a step of the submission that cannot be taken (a texture,
/// vertices expanded, a fill of memory of another kind) reads the
/// destination behind the copy, or a refresh brings another host copy of it
/// up to date ([`plan`], [`elsewhere`]). While such a copy is in the air a
/// submission that refreshes another host copy of its destination, or
/// reads it in a step that is not checked otherwise, waits for it
/// ([`copied_read`]); with the copy done on the CPU it was there at once.
///
/// What stage 2 does not see: code of ours that reads title memory away
/// from a submission's steps (the pass over textures picked by index, while
/// a list is recorded). With the CPU's copy such a read of the destination
/// found the bytes at once; now it finds them when the flight has landed.
/// The landing tells the guards (`crate::watch::landing`), so a texture
/// made from older bytes is made again. This is why stage 2 is its own.
pub(super) fn stage() -> u32 {
    static STAGE: OnceLock<u32> = OnceLock::new();
    *STAGE.get_or_init(|| match std::env::var("VICTORY_CARD_STEPS").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

/// Default-on environment switch (`=0` disables; unset or any other value enables).
fn switch_default_on(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

/// Whether a copy at its place in a list ([`place`]) is only in the way of
/// what is done on the card in front of the lists if that stands behind it in
/// them (`VICTORY_PLACED_ORDER`, on by default; `=0`: wherever it stands), and
/// a submission where it does is cut behind the copy's list ([`cut_for`]).
///
/// The fills of constant buffers read the title's ring (7,500 a frame in the
/// opening), and one copy of a few hundred bytes a frame writes into it at its
/// place in a list. The whole submission was refused for it, and stood 40 to
/// 60 ms until the flights had landed (run n19).
fn placed_order() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PLACED_ORDER") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch_default_on(std::env::var_os("VICTORY_PLACED_ORDER").as_deref()))
}

/// Whether a fill behind a copy at its place in a list that reads only bytes the copy writes is
/// done on the card out of the bytes the copy reads (`VICTORY_PLACED_READS`, on by default;
/// `=0`: the submission is refused for it, [`BEHIND_PLACED`], and waits until the flights have
/// landed).
///
/// In the boat cutscene of the opening this was the one reason submissions were refused for:
/// 0.2 to 0.5 of them a frame, each a wait of about 30 ms for the card, 9 to 14 ms of every
/// frame of the submitting thread (runs v2q and cloud4, 2026-11-27, RTX 4070 SUPER: 37.9 ms a
/// frame where the title asks for 33.3).
fn placed_reads() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch_default_on(std::env::var_os("VICTORY_PLACED_READS").as_deref()))
}

/// Fills of `does` that stand behind a copy at its place, read nothing but bytes it writes and
/// would have to be done on the card (flights write what the copy reads or writes, or what
/// the fill reads): they are made to read the same bytes where the copy takes them from.
/// Returns how many.
///
/// A fill done on the card is done in front of all the lists, the copy at its place in one:
/// the fill would read the destination as it was before the copy. What the copy puts there
/// is its source as the submission finds it (so the CPU does it too, when the submission
/// waits: [`place::Placed`] puts the source's bytes into title memory, the fill reads them
/// there), and that the card holds in front of the lists.
///
/// Left as it is, and refused as before: a fill that reads more than the copy wrote, one
/// whose memory cannot be given bytes on the card, and one with a buffer copy between the
/// copy at its place and itself that writes what either of them reads.
fn read_behind_placed(does: &mut [Does], written: &[(usize, usize)]) -> usize {
    let placed: Vec<(usize, (usize, usize), usize)> = does
        .iter()
        .enumerate()
        .filter_map(|(i, d)| match *d {
            Does::Placed { dst, src, len } => Some((i, (dst, dst + len), src)),
            _ => None,
        })
        .collect();
    if placed.is_empty() {
        return 0;
    }
    let mut moved = 0;
    for i in 0..does.len() {
        let Does::Fill { src, len, asked, to: true } = does[i] else {
            continue;
        };
        // From the fill back: each copy at its place whose bytes it reads (a copy may read
        // what one ahead of it wrote).
        let (mut at, mut before, mut waits) = (src, i, asked);
        let found = loop {
            let Some(&(p, to, from)) = placed.iter().rev().find(|&&(p, to, _)| p < before && meet(to, (at, at + len))) else {
                break before < i;
            };
            let copies = &does[p + 1..before];
            let between =
                |range: (usize, usize)| copies.iter().any(|d| matches!(*d, Does::Copy { dst, len: n, .. } if meet((dst, dst + n), range)));
            if at < to.0 || at + len > to.1 || between((at, at + len)) {
                break false;
            }
            waits |= touches(written, to.0, to.1) || touches(written, from, from + (to.1 - to.0));
            (at, before) = (from + (at - to.0), p);
            if between((at, at + len)) {
                break false;
            }
        };
        // (Nothing in the air writes any of it: title memory has the copy's bytes, the CPU's
        // fill reads them there.)
        if found && waits {
            does[i] = Does::Fill { src: at, len, asked: true, to: true };
            moved += 1;
        }
    }
    if moved > 0 {
        DONE[4].fetch_add(moved as u64, Ordering::Relaxed);
    }
    moved
}

/// Why a submission whose fills read where a copy at its place does ([`read_behind_placed`]) is
/// refused all the same.
const PLACED_READER: &str = "a step other than a fill done on the card reads what a copy at its place writes";

/// Whether a step strictly behind a copy at its place (`p + 1..`) reads its
/// destination when flights may write the copy's source or destination: title
/// memory does not hold that copy's bytes until they have landed
/// (`place::Placed`), so a texture, expanded vertices, an untaken buffer copy
/// or fill, or a subsequent placed copy chaining off `to` would read what was
/// there before. Steps ahead of `p` (`i < p`) read title memory *before* the
/// copy runs and must not trigger a refusal; fills behind `p` that
/// [`read_behind_placed`] already redirected to `Placed.src` no longer overlap
/// `to`. Without this check, fills behind the copy being moved out of the way
/// left other CPU readers behind it unblocked (seen as one character's skin
/// drawn as coloured noise in runs d1 and rel2b of 2026-11-27).
fn placed_read_on_cpu(does: &[Does], written: &[(usize, usize)]) -> bool {
    does.iter().enumerate().any(|(p, d)| {
        let Does::Placed { dst, src, len } = *d else {
            return false;
        };
        if !touches(written, src, src + len) && !touches(written, dst, dst + len) {
            return false;
        }
        let to = (dst, dst + len);
        does[p + 1..].iter().any(|r| match *r {
            Does::Read { from, to: end, .. } => meet((from, end), to),
            Does::Copy { src, len: n, .. } | Does::Fill { src, len: n, .. } => meet((src, src + n), to),
            Does::Placed { src, len: n, .. } => meet((src, src + n), to),
            _ => false,
        })
    })
}

/// Why [`plan`] refuses for [`place`].
const BEHIND_PLACED: &str = "a copy at its place in a list writes what it reads, or reads or writes what it writes";

/// The bytes of our buffer between reading and writing: what one submission
/// may do this way (each place read once, however many fills take it).
const BETWEEN: u64 = 16 << 20;

/// The most steps of a submission done this way.
const MOST: usize = 12288;

/// How a fill's bytes get where its list reads them, if the card brings
/// them.
#[derive(Clone)]
pub(super) enum FillTo {
    /// A descriptor slot that shows the fill's memory, and nothing else does
    /// (title heap, slot): it is made to show our buffer instead.
    Slot(usize, u32),
    /// A buffer the card can write, filled from its beginning.
    Buffer(ID3D12Resource),
}

/// Title memory something in the air writes: the host copy it goes through
/// (`None`: none, the bytes reach title memory when the flight lands), from,
/// to, whether it is the destination of a copy done here, and the highest
/// fence value per engine (`[Direct, Compute]`) among flights writing it.
pub(super) struct Writer {
    shadow: Option<Arc<Shadow>>,
    from: usize,
    to: usize,
    copy: bool,
    fences: [u64; 2],
}

/// What `items` of the line write.
pub(super) fn writers(items: &[Late]) -> Vec<Writer> {
    let mut out = Vec::new();
    let mut last_fences = [0u64; 2];
    for item in items {
        match item {
            Late::Run(flight) => {
                let mut fences = [0u64; 2];
                fences[flight.engine as usize] = flight.fence;
                last_fences = fences;
                for (shadow, ranges) in &flight.back {
                    out.extend(ranges.iter().map(|&(from, to)| Writer {
                        shadow: Some(shadow.clone()),
                        from,
                        to,
                        copy: false,
                        fences,
                    }));
                }
                for &i in &flight.order {
                    // (Up to hundreds of lists in the air, few with read-backs.)
                    let list = flight.lists[i].host();
                    if !list.has_steps(STEP_READ_BACK) {
                        continue;
                    }
                    for &(_, at, [row, rows, pitch]) in &list.deferred().backs {
                        out.push(Writer {
                            shadow: None,
                            from: at,
                            to: at + rows.saturating_sub(1) * pitch + row,
                            copy: false,
                            fences,
                        });
                    }
                }
                out.extend(flight.own.iter().flat_map(|own| own.copied(flight.engine, flight.fence)));
            }
            Late::Write(at, _, bytes) => out.push(Writer {
                shadow: None,
                from: *at,
                to: *at + *bytes,
                copy: false,
                fences: last_fences,
            }),
            Late::Signal(..) => {}
        }
    }
    out
}

/// The steps [`copied_read`] looks at.
const COPIED_READ_STEPS: u16 = STEP_REFRESH | STEP_HOST | STEP_PLANE;

/// The steps [`war_blocked`] looks at.
const WAR_STEPS: u16 = STEP_COPY | STEP_PLACED | STEP_RUN;

/// The steps that can make [`scan_runs`] find a submission blocked (a
/// `Step::Host` or `Step::GpuWrite` alone never does).
const SCAN_BLOCKING: u16 = STEP_COPY | STEP_FILL | STEP_TEXTURE | STEP_PLANE | STEP_RUN | STEP_PLACED;

/// The destinations of copies done here that have not landed, if a step of
/// `runs` is of a kind [`copied_read`] looks at (else it finds nothing in
/// any case): title address, end, and the address of the host copy they go
/// through (0: none). Taken under the line's lock; [`Copies::new`] sorts
/// them outside it.
///
/// (An address stands for its host copy as `Arc::ptr_eq` does: the host
/// copies the steps of `runs` refresh are held by those steps, and were
/// alive beside these when the addresses were taken, so none of them can
/// have the address of one of these, even if that one goes meanwhile.)
pub(super) fn copied_spans(line: &Line, runs: &[&HostList]) -> Vec<(usize, usize, usize)> {
    if stage() < 2 || !runs.iter().any(|l| l.has_steps(COPIED_READ_STEPS)) {
        return Vec::new();
    }
    let flying = line.line.iter().filter_map(|l| match l {
        Late::Run(flight) => flight.own.as_ref(),
        _ => None,
    });
    flying
        .flat_map(|own| own.copied.iter().map(|(shadow, from, to)| (*from, *to, Arc::as_ptr(shadow) as usize)))
        .chain(line.landing.iter().filter(|w| w.copy).map(|w| (w.from, w.to, writer_shadow_key(&w.shadow))))
        .collect()
}

/// [`copied_spans`] by their start, with the greatest end among each and
/// those ahead of it: which of them a range meets is a binary search and a
/// walk back over those that reach into it, not a look at every one for
/// every step.
#[derive(Default)]
pub(super) struct Copies {
    spans: Vec<(usize, usize, usize)>,
    ends: Vec<usize>,
}

impl Copies {
    pub(super) fn new(mut spans: Vec<(usize, usize, usize)>) -> Self {
        spans.sort_unstable_by_key(|s| s.0);
        let mut most = 0;
        let ends = spans
            .iter()
            .map(|s| {
                most = most.max(s.1);
                most
            })
            .collect();
        Self { spans, ends }
    }

    fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Whether one of them with `from < end && start < to` has a host copy
    /// that `of` takes. (Exactly that test, whatever the ranges: also empty
    /// ones.)
    fn meets(&self, start: usize, end: usize, of: impl Fn(usize) -> bool) -> bool {
        // Those from here on start at `end` or later; of those ahead, the
        // walk stops where none ends past `start`.
        let mut k = self.spans.partition_point(|s| s.0 < end);
        while k > 0 && self.ends[k - 1] > start {
            k -= 1;
            let (_, to, shadow) = self.spans[k];
            if start < to && of(shadow) {
                return true;
            }
        }
        false
    }
}

/// Whether `step` refreshes another host copy of a destination in `copies`,
/// or reads it in a step that flights are not waited for otherwise. Only
/// with `copies` not empty (as [`copied_read`] calls it).
fn copied_step(copies: &Copies, step: &Step) -> bool {
    match step {
        Step::Refresh(shadow, at, len) => {
            let shadow = Arc::as_ptr(shadow) as usize;
            copies.meets(*at, *at + *len, |s| s != shadow)
        }
        Step::Host(_, (from, to)) => copies.meets(*from, *to, |_| true),
        Step::Plane((at, len), _) => copies.meets(*at, at.saturating_add(*len), |_| true),
        _ => false,
    }
}

/// Whether `runs` refresh another host copy of a destination in `copies`,
/// or read it in a step that flights are not waited for otherwise
/// (`Step::Host`): that reads title memory, where the copy is not yet.
pub(super) fn copied_read(copies: &Copies, runs: &[&HostList]) -> bool {
    if copies.is_empty() {
        return false;
    }
    runs.iter().any(|list| {
        if !list.has_steps(COPIED_READ_STEPS) {
            return false;
        }
        list.deferred().copies.iter().any(|step| copied_step(copies, step))
    })
}

/// Whether `step` is a CPU write to title memory that overlaps an
/// in-flight `in_place` GPU read in `in_place_reads` ([`war_blocked`]).
fn war_step(in_place_reads: &[(usize, usize)], step: &Step) -> bool {
    match step {
        &Step::Copy(dst, _, len) => touches(in_place_reads, dst, dst.saturating_add(len)),
        Step::Placed(p) => touches(in_place_reads, p.dst, p.dst.saturating_add(p.len)),
        Step::Run(_) => true,
        _ => false,
    }
}

/// Whether `runs` contain a CPU write to title memory (`Step::Copy`,
/// `Step::Placed`, or `Step::Run`) that overlaps an in-flight `in_place`
/// GPU read in `in_place_reads` (Write-After-Read hazard).
pub(super) fn war_blocked(in_place_reads: &[(usize, usize)], runs: &[&HostList]) -> bool {
    if in_place_reads.is_empty() {
        return false;
    }
    runs.iter().any(|list| {
        if !list.has_steps(WAR_STEPS) {
            return false;
        }
        list.deferred().copies.iter().any(|step| war_step(in_place_reads, step))
    })
}

/// Checks whether any CPU-side step left untaken by `chosen` writes over an
/// in-flight `in_place` card-step read (WAR hazard).
fn has_war_conflict(does: &[Does], chosen: &[(usize, u32)], in_place_reads: &[(usize, usize)]) -> Option<&'static str> {
    if in_place_reads.is_empty() {
        return None;
    }
    let is_taken = |idx: usize| chosen.binary_search_by_key(&idx, |&(i, _)| i).is_ok();
    for (i, d) in does.iter().enumerate() {
        if is_taken(i) {
            continue;
        }
        match *d {
            Does::Copy { dst, len, .. } if touches(in_place_reads, dst, dst.saturating_add(len)) => {
                return Some("a CPU buffer copy writes what an in-flight in-place card step reads");
            }
            Does::Placed { dst, len, .. } if touches(in_place_reads, dst, dst.saturating_add(len)) => {
                return Some("a placed copy writes what an in-flight in-place card step reads");
            }
            Does::Run => return Some("a step of ours runs while an in-place card step reads"),
            _ => {}
        }
    }
    None
}

/// What a step of a submission does to title memory, as the plan sees it.
/// `asked`: flights in the air stop it from being done on the CPU now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Does {
    Copy { dst: usize, src: usize, len: usize, asked: bool },
    /// `to`: its memory can be given the bytes on the card.
    Fill { src: usize, len: usize, asked: bool, to: bool },
    /// Another read on the CPU (a texture, vertices expanded).
    Read { from: usize, to: usize, asked: bool },
    /// A refresh of a host copy (named by its address).
    #[cfg(test)]
    Refresh { shadow: usize, from: usize, to: usize },
    /// A copy that its list does on the card ([`place`]).
    Placed { dst: usize, src: usize, len: usize },
    /// Anything, anywhere.
    Run,
}

fn meet(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The bytes `d` reads and writes as a copy or a fill (empty ranges for
/// what it does not).
fn reads_writes(d: &Does) -> Option<((usize, usize), (usize, usize))> {
    match *d {
        Does::Copy { dst, src, len, .. } => Some(((src, src + len), (dst, dst + len))),
        Does::Fill { src, len, .. } => Some(((src, src + len), (0, 0))),
        _ => None,
    }
}

fn touched(ranges: &[(usize, usize)], r: (usize, usize)) -> bool {
    touches(ranges, r.0, r.1)
}

/// The steps of `does` (by place) to be done on the card, in order, each
/// with its level; or why not. All that are asked for, and every copy and
/// fill that is in the way of one that is done there: it writes what that
/// one reads or writes, or reads what it writes, whichever comes first. So
/// what is left on the CPU writes none of their bytes, and reads of them
/// only what a taken copy has not been told to write yet: bytes a step
/// ahead of it reads, in title memory as it is.
///
/// `behind`: for [`BEHIND_PLACED`], the copy at its place and the first step
/// behind it that is in its way.
///
/// Steps of a level are done together, every read before every write; a
/// step that writes what an earlier one reads or writes, or reads what it
/// writes, is of a higher level. Our list does them level by level.
fn plan(does: &[Does], stage: u32, by_order: bool, behind: &mut Option<(usize, usize)>) -> Result<Vec<(usize, u32)>, &'static str> {
    let takes = |d: &Does| match *d {
        Does::Copy { .. } if stage < 2 => Err("a buffer copy (VICTORY_CARD_STEPS=2 does it on the card)"),
        Does::Fill { to: false, .. } => Err("a fill of memory the card cannot be given the bytes of"),
        _ => Ok(()),
    };
    let mut more = Vec::new();
    let (mut copies_in, mut placed_in) = (false, false);
    for (i, d) in does.iter().enumerate() {
        match *d {
            Does::Run => return Err("a step of ours runs"),
            Does::Read { asked: true, .. } => return Err("a texture reads it"),
            Does::Copy { asked: true, .. } | Does::Fill { asked: true, .. } => more.push(i),
            _ => {}
        }
        copies_in |= matches!(d, Does::Copy { .. });
        placed_in |= matches!(d, Does::Placed { .. });
    }
    // Without a buffer copy or a copy at its place (most submissions: fills,
    // textures and the like) nothing writes: what is asked for is all that
    // is taken, on one level, and nothing it holds up or stands behind is
    // looked for (none would be found). Refused as below, for the same first
    // reason.
    if !copies_in && !placed_in {
        for &i in &more {
            takes(&does[i])?;
        }
        if more.len() > MOST {
            return Err("too many steps depend on it");
        }
        return Ok(more.into_iter().map(|i| (i, 0)).collect());
    }
    let mut taken = vec![false; does.len()];
    let mut taken_count = 0usize;
    let (mut read, mut written) = (Vec::new(), Vec::new());
    while !more.is_empty() {
        // (Joined once for the round: one by one the 2,800 fills of a frame
        // sorted the ranges each time, 16 ms of the submitting thread.)
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        for i in std::mem::take(&mut more) {
            takes(&does[i])?;
            if !taken[i] {
                taken[i] = true;
                taken_count += 1;
            }
            if let Some((r, w)) = reads_writes(&does[i]) {
                if w.0 < w.1 {
                    if meet(r, w) {
                        return Err("a copy onto itself");
                    }
                    writes.push(w);
                }
                reads.push(r);
            }
        }
        join_ranges(&mut read, reads);
        if !writes.is_empty() {
            join_ranges(&mut written, writes);
        }
        if taken_count > MOST {
            return Err("too many steps depend on it");
        }
        // (Nothing written and no buffer copy: none of the tests below can
        // hold, a fill writing nothing.)
        if written.is_empty() && !copies_in {
            continue;
        }
        for (i, d) in does.iter().enumerate() {
            // A fill that cannot be taken is looked at below.
            if taken[i] || matches!(d, Does::Fill { to: false, .. }) {
                continue;
            }
            if let Some((r, w)) = reads_writes(d)
                && (touched(&written, r) || touched(&written, w) || touched(&read, w))
            {
                more.push(i);
            }
        }
    }
    // A copy at its place in a list comes after what is done in front of all
    // of them: as it should after the steps ahead of it, but not after those
    // behind it that read or write its bytes.
    for (p, d) in does.iter().enumerate() {
        if !placed_in {
            break;
        }
        if let Does::Placed { dst, src, len } = *d
            && (touched(&read, (dst, dst + len)) || touched(&written, (dst, dst + len)) || touched(&written, (src, src + len)))
        {
            let (to, from) = ((dst, dst + len), (src, src + len));
            let in_the_way = |i: usize| {
                reads_writes(&does[i]).is_some_and(|(r, w)| meet(r, to) || w.0 < w.1 && (meet(w, to) || meet(w, from)))
            };
            let found = (p + 1..does.len()).find(|&i| taken[i] && in_the_way(i));
            *behind = found.map(|i| (p, i));
            if !by_order || found.is_some() {
                return Err(BEHIND_PLACED);
            }
        }
    }
    let order: Vec<usize> = (0..does.len()).filter(|&i| taken[i]).collect();
    // What stays on the CPU and reads what an earlier taken copy writes
    // would read it too early. (Only taken copies write: without any written
    // nothing is.)
    let mut behind: Vec<(usize, usize)> = Vec::new();
    for (i, d) in does.iter().enumerate() {
        if written.is_empty() {
            break;
        }
        if taken[i] {
            if let Some((_, w)) = reads_writes(d)
                && w.0 < w.1
            {
                join_ranges(&mut behind, [w]);
            }
            continue;
        }
        match *d {
            Does::Read { from, to, .. } if touched(&behind, (from, to)) => {
                return Err("a texture or expanded vertices read what it writes");
            }
            Does::Fill { src, len, .. } if touched(&behind, (src, src + len)) => {
                return Err("a fill of memory the card cannot be given the bytes of reads what it writes");
            }
            _ => {}
        }
    }
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(order.len());
    // The copies among them, which alone put others behind them or have to
    // stand behind others.
    let mut copies: Vec<usize> = Vec::new();
    for &i in &order {
        let Some((r, w)) = reads_writes(&does[i]) else {
            continue;
        };
        let writes = w.0 < w.1;
        let mut level = 0;
        // Behind what writes what this reads or writes, and, if this
        // writes, behind what reads it.
        if writes {
            for &(j, at) in &out {
                if at >= level
                    && let Some((jr, jw)) = reads_writes(&does[j])
                    && (meet(jw, r) || meet(jw, w) || meet(jr, w))
                {
                    level = at + 1;
                }
            }
        } else {
            for &k in &copies {
                let (j, at) = out[k];
                if at >= level
                    && let Some((_, jw)) = reads_writes(&does[j])
                    && meet(jw, r)
                {
                    level = at + 1;
                }
            }
        }
        if writes {
            copies.push(out.len());
        }
        out.push((i, level));
    }
    Ok(out)
}

/// Whether a refresh of `does` brings a host copy other than `shadow` up to
/// date in `[from, to)`.
#[cfg(test)]
fn elsewhere(does: &[Does], shadow: usize, from: usize, to: usize) -> bool {
    does.iter().any(|d| match *d {
        Does::Refresh { shadow: s, from: a, to: b } => s != shadow && meet((a, b), (from, to)),
        _ => false,
    })
}

/// Collects all `Step::Refresh` spans across `runs` (locking only lists that
/// actually contain refreshes). Called lazily ONLY when a `Does::Copy` is
/// chosen (0% of normal gameplay frames).
fn collect_refreshes(runs: &[&HostList]) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for list in runs {
        if !list.has_steps(STEP_REFRESH) {
            continue;
        }
        for step in &list.deferred().copies {
            if let Step::Refresh(shadow, at, len) = step {
                out.push((Arc::as_ptr(shadow) as usize, *at, *at + *len));
            }
        }
    }
    out
}

/// Whether any collected refresh brings a host copy other than `shadow` up to
/// date in `[from, to)`.
fn elsewhere_refreshes(refreshes: &[(usize, usize, usize)], shadow: usize, from: usize, to: usize) -> bool {
    refreshes.iter().any(|&(s, a, b)| s != shadow && meet((a, b), (from, to)))
}

#[inline]
fn writer_shadow_key(shadow: &Option<Arc<Shadow>>) -> usize {
    shadow.as_ref().map_or(0, |s| Arc::as_ptr(s) as usize)
}

/// Sorted, coalesced index of in-flight [`Writer`] intervals with prefix
/// `max_to` bounds (O(log W) overlap queries) and a 1-entry conflict-free hot
/// cache for sequential constant-ring fills.
struct WriterIndex {
    intervals: Vec<Writer>,
    prefix_max_to: Vec<usize>,
    /// `(safe_from, safe_to, shadow, fences)`: every query `[from, to)` inside
    /// `[safe_from, safe_to)` is guaranteed to overlap a writer of `shadow`,
    /// lie inside `shadow.span()`, and overlap zero conflicting writers.
    hot: Option<(usize, usize, Arc<Shadow>, [u64; 2])>,
    /// Highest fence value per engine (`[Direct, Compute]`) among writers that
    /// overlapped any [`Self::holder`] query so far.
    dep_fence: [u64; 2],
}

impl WriterIndex {
    fn new(mut writers: Vec<Writer>) -> Self {
        writers.retain(|w| w.from < w.to);
        writers.sort_unstable_by_key(|w| (writer_shadow_key(&w.shadow), w.from, w.to));
        let mut intervals: Vec<Writer> = Vec::with_capacity(writers.len());
        for w in writers {
            match intervals.last_mut() {
                Some(last) if writer_shadow_key(&last.shadow) == writer_shadow_key(&w.shadow) && w.from <= last.to => {
                    last.to = last.to.max(w.to);
                    last.copy |= w.copy;
                    last.fences[0] = last.fences[0].max(w.fences[0]);
                    last.fences[1] = last.fences[1].max(w.fences[1]);
                }
                _ => intervals.push(w),
            }
        }
        intervals.sort_unstable_by_key(|w| (w.from, w.to));
        let mut prefix_max_to = Vec::with_capacity(intervals.len());
        let mut running_max = 0usize;
        for w in &intervals {
            running_max = running_max.max(w.to);
            prefix_max_to.push(running_max);
        }
        Self {
            intervals,
            prefix_max_to,
            hot: None,
            dep_fence: [0; 2],
        }
    }

    fn push(&mut self, w: Writer) {
        if w.from >= w.to {
            return;
        }
        self.hot = None;
        let pos = self.intervals.partition_point(|x| (x.from, x.to) <= (w.from, w.to));
        self.intervals.insert(pos, w);
        self.prefix_max_to.resize(self.intervals.len(), 0);
        let mut running_max = if pos > 0 { self.prefix_max_to[pos - 1] } else { 0 };
        for i in pos..self.intervals.len() {
            running_max = running_max.max(self.intervals[i].to);
            self.prefix_max_to[i] = running_max;
        }
    }

    /// Computes the maximal sub-interval of `[writer.0.max(span.0), writer.1.min(span.1))`
    /// around `query` that overlaps no writer with a different shadow, together with
    /// the union of per-engine fences across all same-shadow writers inside it.
    fn safe_window(
        &self,
        query: (usize, usize),
        writer: (usize, usize),
        shadow_ptr: usize,
        span: (usize, usize),
    ) -> Option<(usize, usize, [u64; 2])> {
        let (from, to) = query;
        let mut safe_from = writer.0.max(span.0);
        let mut safe_to = writer.1.min(span.1);
        let mut fences = [0u64; 2];
        let hi = self.intervals.partition_point(|w| w.from < safe_to);
        let mut k = hi;
        while k > 0 && self.prefix_max_to[k - 1] > safe_from {
            k -= 1;
            let w = &self.intervals[k];
            if w.to <= safe_from {
                continue;
            }
            if writer_shadow_key(&w.shadow) != shadow_ptr {
                if w.to <= from {
                    safe_from = safe_from.max(w.to);
                } else if w.from >= to {
                    safe_to = safe_to.min(w.from);
                } else {
                    return None;
                }
            } else {
                fences[0] = fences[0].max(w.fences[0]);
                fences[1] = fences[1].max(w.fences[1]);
            }
        }
        (safe_from < safe_to).then_some((safe_from, safe_to, fences))
    }

    /// The host copy that holds `[from, to)` on the card once what `self`
    /// writes is there: the one they all write it through, or without any the
    /// one shaders would be given.
    fn holder(&mut self, from: usize, to: usize) -> Result<Arc<Shadow>, &'static str> {
        if let Some((safe_from, safe_to, ref s, fences)) = self.hot
            && from >= safe_from
            && to <= safe_to
        {
            self.dep_fence[0] = self.dep_fence[0].max(fences[0]);
            self.dep_fence[1] = self.dep_fence[1].max(fences[1]);
            return Ok(s.clone());
        }
        let hi = self.intervals.partition_point(|w| w.from < to);
        let mut found: Option<&Arc<Shadow>> = None;
        let mut match_span: Option<(usize, usize)> = None;
        let mut hit_fences = [0u64; 2];
        let mut k = hi;
        while k > 0 && self.prefix_max_to[k - 1] > from {
            k -= 1;
            let w = &self.intervals[k];
            if w.to <= from {
                continue;
            }
            match (&w.shadow, found) {
                (None, _) => return Err("a read-back or a value behind a flight is written there"),
                (Some(s), Some(f)) if !Arc::ptr_eq(s, f) => return Err("flights write it through two host copies"),
                (Some(s), _) => {
                    found = Some(s);
                    hit_fences[0] = hit_fences[0].max(w.fences[0]);
                    hit_fences[1] = hit_fences[1].max(w.fences[1]);
                    if w.from <= from && to <= w.to {
                        match_span = match match_span {
                            Some((a, b)) if (b - a) >= (w.to - w.from) => Some((a, b)),
                            _ => Some((w.from, w.to)),
                        };
                    }
                }
            }
        }
        let shadow = match found {
            Some(s) => s.clone(),
            None => crate::shadow::find(from as u64, (to - from) as u64).ok_or("no host copy of it")?,
        };
        let (start, len) = shadow.span();
        if (from as u64) < start || to as u64 > start + len {
            return Err("host copy holds only part of it");
        }
        self.dep_fence[0] = self.dep_fence[0].max(hit_fences[0]);
        self.dep_fence[1] = self.dep_fence[1].max(hit_fences[1]);
        if let Some(writer) = match_span
            && let Some((safe_from, safe_to, win_fences)) = self.safe_window(
                (from, to),
                writer,
                Arc::as_ptr(&shadow) as usize,
                (start as usize, start.saturating_add(len) as usize),
            )
        {
            self.hot = Some((safe_from, safe_to, shadow.clone(), win_fences));
        }
        Ok(shadow)
    }
}

#[cfg(test)]
fn holder(writers: &[Writer], from: usize, to: usize) -> Result<Arc<Shadow>, &'static str> {
    let copied: Vec<Writer> = writers
        .iter()
        .map(|w| Writer {
            shadow: w.shadow.clone(),
            from: w.from,
            to: w.to,
            copy: w.copy,
            fences: w.fences,
        })
        .collect();
    WriterIndex::new(copied).holder(from, to)
}

/// Fused single-pass scan of `runs` locking each relevant `list.deferred()` at
/// most once, combining `blocked_by`, `does_of` (without `Step::Refresh`),
/// `collect_fill_tos`, and `sub_writes`.
struct RunsScan {
    blocked: bool,
    /// A `Step::Placed` with CPU-side upload source (`from.is_some()`) overlaps
    /// in-flight writes (`place::Waits::Yes`) and must wait before preparing.
    placed_waits_yes: bool,
    does: Vec<Does>,
    steps: Vec<(usize, usize)>,
    /// `(does_idx, Option<FillTo>)` in strictly ascending `does_idx` order.
    fill_tos: Vec<(usize, Option<FillTo>)>,
    /// Raw submission write ranges (`Step::GpuWrite` + `Step::Placed`) for `allow_direct`.
    raw_writes: Vec<(usize, usize)>,
    /// [`copied_read`] of the `copies` given.
    copied_read: bool,
    /// [`war_blocked`] of the `in_place_reads` given.
    war_blocked: bool,
}

/// Also [`copied_read`] of `copies` and [`war_blocked`] of `in_place_reads`
/// in the same pass (each list's steps locked and walked once, not up to
/// three times).
fn scan_runs(
    written: &[(usize, usize)],
    runs: &[&HostList],
    collect_fill_tos: bool,
    collect_writes: bool,
    copies: &Copies,
    in_place_reads: &[(usize, usize)],
    port_air: bool,
) -> RunsScan {
    let wanted = STEP_COPY
        | STEP_FILL
        | STEP_TEXTURE
        | STEP_PLANE
        | STEP_HOST
        | STEP_RUN
        | STEP_PLACED
        | if collect_writes { STEP_GPU_WRITE } else { 0 };
    let mut blocked = false;
    let mut placed_waits_yes = false;
    let mut does = Vec::new();
    let mut steps = Vec::new();
    let mut fill_tos = Vec::new();
    let mut raw_writes = Vec::new();
    let mut placed_for_readers: Vec<(usize, usize)> = Vec::new();
    let mut placed_cpu_srcs: Vec<(usize, usize)> = Vec::new();
    let (mut copied, mut war) = (false, false);

    for (list_idx, list) in runs.iter().enumerate() {
        // Each of the three looks at the lists it looks at alone (by the
        // kinds of their steps), until it has found what it looks for.
        let scanned = list.has_steps(wanted);
        let copied_here = !copied && !copies.is_empty() && list.has_steps(COPIED_READ_STEPS);
        let war_here = !war && !in_place_reads.is_empty() && list.has_steps(WAR_STEPS);
        if !scanned && !copied_here && !war_here {
            continue;
        }
        let deferred = list.deferred();
        if !scanned {
            copied |= copied_here && deferred.copies.iter().any(|step| copied_step(copies, step));
            war |= war_here && deferred.copies.iter().any(|step| war_step(in_place_reads, step));
            continue;
        }
        let (mut copied_here, mut war_here) = (copied_here, war_here);
        for (i, step) in deferred.copies.iter().enumerate() {
            if copied_here && copied_step(copies, step) {
                (copied, copied_here) = (true, false);
            }
            if war_here && war_step(in_place_reads, step) {
                (war, war_here) = (true, false);
            }
            match step {
                &Step::Copy(dst, src, len) => {
                    // (With `port_air`: a copy out of in-place memory is read behind the flights.)
                    let asked = copy_blocked(written, dst, src, len).is_some()
                        || (port_air && crate::port::reads_in_place(src, len));
                    blocked |= asked;
                    does.push(Does::Copy { dst, src, len, asked });
                    steps.push((list_idx, i));
                }
                Step::Fill(_, src, len, to) => {
                    let asked = read_blocked(written, *src, *len);
                    blocked |= asked;
                    if collect_fill_tos && let Some(target) = to {
                        fill_tos.push((does.len(), Some(target.clone())));
                    }
                    does.push(Does::Fill {
                        src: *src,
                        len: *len,
                        asked,
                        to: to.is_some(),
                    });
                    steps.push((list_idx, i));
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    let asked = touches(written, at, at + len);
                    blocked |= asked;
                    does.push(Does::Read {
                        from: at,
                        to: at + len,
                        asked,
                    });
                    steps.push((list_idx, i));
                }
                &Step::Plane((at, len), _) => {
                    let end = at.saturating_add(len);
                    let asked = touches(written, at, end);
                    blocked |= asked;
                    does.push(Does::Read { from: at, to: end, asked });
                    steps.push((list_idx, i));
                }
                &Step::Host(_, (from, to)) if from < to => {
                    does.push(Does::Read { from, to, asked: false });
                    steps.push((list_idx, i));
                }
                Step::Run(_) => {
                    blocked = true;
                    does.push(Does::Run);
                    steps.push((list_idx, i));
                }
                Step::Placed(p) => {
                    match p.waits(written) {
                        place::Waits::No => {}
                        place::Waits::ForReaders => placed_for_readers.push((p.dst, p.dst + p.len)),
                        place::Waits::Yes => {
                            blocked = true;
                            placed_waits_yes = true;
                        }
                    }
                    if p.from.is_some() {
                        placed_cpu_srcs.push((p.src, p.src + p.len));
                    }
                    if collect_writes && p.len > 0 {
                        raw_writes.push((p.dst, p.dst.saturating_add(p.len)));
                    }
                    does.push(Does::Placed {
                        dst: p.dst,
                        src: p.src,
                        len: p.len,
                    });
                    steps.push((list_idx, i));
                }
                &Step::GpuWrite(_, at, len) => {
                    if collect_writes && len > 0 {
                        raw_writes.push((at, at.saturating_add(len)));
                    }
                }
                Step::Refresh(..) | Step::Host(..) => {}
            }
        }
    }

    if !blocked && !placed_for_readers.is_empty() {
        join_ranges(&mut placed_for_readers, []);
        blocked = does.iter().any(|d| match *d {
            Does::Copy { src, len, .. } | Does::Fill { src, len, .. } => {
                touches(&placed_for_readers, src, src + len)
            }
            Does::Read { from, to, .. } => touches(&placed_for_readers, from, to),
            _ => false,
        }) || placed_cpu_srcs
            .iter()
            .any(|&(src, end)| touches(&placed_for_readers, src, end));
    }

    RunsScan {
        blocked,
        placed_waits_yes,
        does,
        steps,
        fill_tos,
        raw_writes,
        copied_read: copied,
        war_blocked: war,
    }
}

/// With flights in the air: before which of `runs` the submission is cut so
/// that what reads or writes the bytes of a copy at its place in an earlier
/// list ([`BEHIND_PLACED`]) is done on the card in front of a submission of
/// its own, behind that copy.
pub(super) fn cut_for(runs: &[&HostList]) -> Option<usize> {
    if stage() == 0 || !relay_exact() || !placed_order() || runs.len() < 2 {
        return None;
    }
    // (Most submissions have none.)
    let first = runs.iter().position(|l| l.has_steps(STEP_PLACED))?;
    if first + 1 == runs.len() {
        return None;
    }
    let written = line().written.clone();
    if written.is_empty() {
        return None;
    }
    let scan = scan_runs(&written, runs, false, false, &Copies::default(), &[], false);
    if !scan.blocked {
        return None;
    }
    let mut behind = None;
    if plan(&scan.does, stage(), true, &mut behind) != Err(BEHIND_PLACED) {
        return None;
    }
    let (placed, reader) = behind?;
    let cut = scan.steps[placed].0 + 1;
    (scan.steps[reader].0 >= cut).then_some(cut)
}

/// Whether every page of `[from, to)` can be read (through the kernel:
/// asking Windows walks the page tables, milliseconds in the title's heap).
/// Keeps a 2-entry MRU cache of the most recent readable 4 KiB pages in front
/// of a per-submission set so sequential constant-ring fills bypass hashing.
struct MappedPages {
    last: [usize; 2],
    known: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
}

impl MappedPages {
    fn new() -> Self {
        Self {
            last: [usize::MAX; 2],
            known: Default::default(),
        }
    }

    fn all_mapped(&mut self, from: usize, to: usize) -> bool {
        self.all_mapped_with(from, to, |addr| read_into(addr as *const u8, &mut [0]))
    }

    fn all_mapped_with(&mut self, from: usize, to: usize, mut probe: impl FnMut(usize) -> bool) -> bool {
        const PAGE: usize = 4096;
        let first = from / PAGE;
        let end = to.div_ceil(PAGE);
        if first + 1 == end && (first == self.last[0] || first == self.last[1]) {
            return true;
        }
        for page in first..end {
            if page == self.last[0] || page == self.last[1] {
                continue;
            }
            if !self.known.contains(&page) {
                if !probe((page * PAGE).max(from)) {
                    return false;
                }
                self.known.insert(page);
            }
            self.last[1] = self.last[0];
            self.last[0] = page;
        }
        true
    }
}

/// A table by addresses and numbers of ours.
type HashMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<AddressHash>>;

/// Whether a level-0 slot fill can point directly at `from`'s card-side VRAM
/// buffer instead of copying into `between` first.
#[allow(clippy::too_many_arguments)]
fn direct_view_fits(
    level: u32,
    len: usize,
    carded: bool,
    in_place: bool,
    gpu: u64,
    offset: u64,
    width: u64,
    src: usize,
    sub_writes: &[(usize, usize)],
    allow_direct: bool,
) -> bool {
    const LARGEST_CBV: usize = 64 << 10;
    if !allow_direct || level != 0 || !carded || in_place || len == 0 || len > LARGEST_CBV {
        return false;
    }
    let cbv_bytes = (len as u64).next_multiple_of(256);
    gpu.is_multiple_of(256)
        && offset.checked_add(cbv_bytes).is_some_and(|end| end <= width)
        && !touches(sub_writes, src, src.saturating_add(cbv_bytes as usize))
}

/// A step done on the card.
struct Op {
    from: (Arc<Shadow>, usize),
    len: usize,
    /// Its place in the buffer between (0 for [`To::DirectSlot`]).
    at: u64,
    level: u32,
    to: To,
    /// The first op to read its place (a place is read into `between` once,
    /// whichever ops take its bytes; false for [`To::DirectSlot`]).
    first: bool,
}

/// The span of each host copy over `ranges` (host copy, from, to), keyed by
/// its address: what one refresh of it brings up to date. A run of ranges
/// of one host copy is joined first and the table asked once for it (most
/// ops of a submission read the title's heap); the host copies go into the
/// table in the same order as with each range entered alone, so it holds
/// them in the same order too.
fn refresh_spans<'a, T: 'a>(ranges: impl IntoIterator<Item = (&'a Arc<T>, usize, usize)>) -> ByCopy<(Arc<T>, usize, usize)> {
    fn enter<T>(spans: &mut ByCopy<(Arc<T>, usize, usize)>, (shadow, from, to): (&Arc<T>, usize, usize)) {
        let span = spans.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| (shadow.clone(), from, to));
        (span.1, span.2) = (span.1.min(from), span.2.max(to));
    }
    let mut spans = ByCopy::default();
    let mut run: Option<(&Arc<T>, usize, usize)> = None;
    for (shadow, from, to) in ranges {
        if let Some((of, start, end)) = &mut run
            && Arc::ptr_eq(of, shadow)
        {
            (*start, *end) = ((*start).min(from), (*end).max(to));
            continue;
        }
        if let Some(done) = run.replace((shadow, from, to)) {
            enter(&mut spans, done);
        }
    }
    if let Some(done) = run {
        enter(&mut spans, done);
    }
    spans
}

enum To {
    /// A host copy, and the title address.
    Copy(Arc<Shadow>, usize),
    /// A descriptor slot (title heap, slot) viewing `between`.
    Slot(usize, u32),
    /// A descriptor slot (title heap, slot) viewing `from.0.buffer` directly.
    DirectSlot(usize, u32),
    /// A buffer's beginning.
    Buffer(ID3D12Resource),
}

/// Builds the stage-scoped Enhanced global barriers required before level 0 of
/// `card_steps` runs (zero heap allocation):
/// - `has_reads`: prior UAV/copy writes visible to `COPY` (`COPY_SOURCE`).
/// - `has_writes`: prior buffer reads/writes finish before `COPY` (`COPY_DEST`),
///   preventing WAR/WAW races across placed aliases.
/// - `has_direct_slots`: prior UAV/copy writes visible to `ALL_SHADING`
///   (`CONSTANT_BUFFER`) for direct CBV views (`To::DirectSlot`).
///
/// Never combines `COPY_SOURCE | COPY_DEST` in one barrier and never pairs
/// `ACCESS_COMMON` with non-`SYNC_ALL` scopes.
#[cfg(test)]
fn first_enhanced_barriers(
    has_reads: bool,
    has_writes: bool,
    has_direct_slots: bool,
) -> ([D3D12_GLOBAL_BARRIER; 3], usize) {
    first_enhanced_barriers_for(has_reads, has_writes, has_direct_slots, false)
}

fn first_enhanced_barriers_for(
    has_reads: bool,
    has_writes: bool,
    has_direct_slots: bool,
    is_compute: bool,
) -> ([D3D12_GLOBAL_BARRIER; 3], usize) {
    let mut out = [D3D12_GLOBAL_BARRIER::default(); 3];
    let mut n = 0usize;
    let write_sync = if is_compute {
        D3D12_BARRIER_SYNC_COMPUTE_SHADING
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
    } else {
        D3D12_BARRIER_SYNC_ALL_SHADING
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
    };
    let write_access =
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST;
    if has_reads {
        out[n] = D3D12_GLOBAL_BARRIER {
            SyncBefore: write_sync,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: write_access,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
        };
        n += 1;
    }
    if has_writes {
        let (rw_sync, rw_access) = if is_compute {
            (
                write_sync | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                write_access
                    | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
                    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                    | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
                    | D3D12_BARRIER_ACCESS_COPY_SOURCE,
            )
        } else {
            (
                write_sync
                    | D3D12_BARRIER_SYNC_VERTEX_SHADING
                    | D3D12_BARRIER_SYNC_INDEX_INPUT
                    | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                write_access
                    | D3D12_BARRIER_ACCESS_VERTEX_BUFFER
                    | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
                    | D3D12_BARRIER_ACCESS_INDEX_BUFFER
                    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                    | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
                    | D3D12_BARRIER_ACCESS_COPY_SOURCE,
            )
        };
        out[n] = D3D12_GLOBAL_BARRIER {
            SyncBefore: rw_sync,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: rw_access,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_DEST,
        };
        n += 1;
    }
    if has_direct_slots {
        out[n] = D3D12_GLOBAL_BARRIER {
            SyncBefore: write_sync,
            SyncAfter: if is_compute {
                D3D12_BARRIER_SYNC_COMPUTE_SHADING
            } else {
                D3D12_BARRIER_SYNC_ALL_SHADING
            },
            AccessBefore: write_access,
            AccessAfter: D3D12_BARRIER_ACCESS_CONSTANT_BUFFER,
        };
        n += 1;
    }
    (out, n)
}

/// Records a level of what [`stage`] describes into `host_list` (open): `reads`
/// are copied into `between` (source, offset in it, offset in `between`,
/// bytes), then `writes` out of it (destination, offset in it, offset in
/// `between`, bytes). Tracks `between_state` across levels and emits
/// stage-scoped Enhanced global barriers on `first` (falling back to legacy
/// aliasing+UAV barriers only when Enhanced Barriers are unavailable) so
/// earlier shader/copy writes through any placed `Shadow` or `crate::memory`
/// alias are visible before `CopyBufferRegion` or `To::DirectSlot` CBV reads.
#[allow(clippy::too_many_arguments)]
fn record(
    first: bool,
    has_direct_slots: bool,
    host: &Host,
    host_list: &HostList,
    between: &ID3D12Resource,
    between_state: &mut D3D12_RESOURCE_STATES,
    reads: &[(&ID3D12Resource, u64, u64, u64)],
    writes: &[(&ID3D12Resource, u64, u64, u64)],
) {
    let list = &host_list.list;
    let is_compute = host_list.is_compute();
    let common = D3D12_RESOURCE_STATE_COMMON;
    let (source, dest) = (D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    if reads.is_empty() && writes.is_empty() {
        if first && has_direct_slots {
            let (first_gb, n) = first_enhanced_barriers_for(false, false, true, is_compute);
            // SAFETY: an open list; valid Enhanced global barrier (or legacy fallback).
            unsafe { place::global_barriers(host, list, host_list.list7(), &first_gb[..n]) };
        }
        return;
    }
    let mut sources: Vec<&ID3D12Resource> = Vec::new();
    let mut dests: Vec<&ID3D12Resource> = Vec::new();
    for (all, out) in [(reads, &mut sources), (writes, &mut dests)] {
        for &(buffer, ..) in all {
            if !out.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                out.push(buffer);
            }
        }
    }
    let both = |b: &ID3D12Resource| dests.iter().any(|d| d.as_raw() == b.as_raw());
    let next_between = if writes.is_empty() {
        D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
    } else {
        source | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
    };
    let mut barriers = Vec::with_capacity(1 + sources.len());
    if !reads.is_empty() {
        barriers.push(transition(between, dest, next_between));
    } else if *between_state != next_between {
        barriers.push(transition(between, *between_state, next_between));
    }
    barriers.extend(sources.iter().map(|b| transition(b, source, if both(b) { dest } else { common })));
    let done: Vec<D3D12_RESOURCE_BARRIER> = dests.iter().map(|b| transition(b, dest, common)).collect();
    // SAFETY: an open list; live buffers, and the callers' ranges lie in
    // them. The buffers start in the common state (the list is the first of
    // its call) and are promoted by their first use.
    unsafe {
        if first {
            // Stage-scoped Enhanced global barriers (or legacy fallback): earlier
            // lists' shaders/copies may have read or written any placed `Shadow`
            // or `crate::memory` alias overlapping these buffers.
            let (first_gb, n) = first_enhanced_barriers_for(
                !reads.is_empty(),
                !writes.is_empty(),
                has_direct_slots,
                is_compute,
            );
            place::global_barriers(host, list, host_list.list7(), &first_gb[..n]);
        }
        if !reads.is_empty() && *between_state != common {
            list.ResourceBarrier(&[transition(between, *between_state, dest)]);
        }
        for &(buffer, offset, at, len) in reads {
            list.CopyBufferRegion(between, at, buffer, offset, len);
        }
        if !barriers.is_empty() {
            list.ResourceBarrier(&barriers);
        }
        *between_state = next_between;
        for &(buffer, offset, at, len) in writes {
            list.CopyBufferRegion(buffer, offset, between, at, len);
        }
        if !done.is_empty() {
            list.ResourceBarrier(&done);
        }
    }
}

/// The list in front of a submission's, and its buffer ([`BETWEEN`] bytes).
struct Own {
    list: HostList,
    between: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded, and the list is touched by one
// thread at a time (the submitting one until it is sent, then the one that
// lands it, then nobody until it is taken out of `POOL`).
unsafe impl Send for Own {}

/// Those that have landed: closed, their steps dropped, partitioned by list
/// type (`[0] = DIRECT`, `[1] = COMPUTE`).
static POOL: [Mutex<Vec<Own>>; 2] = [const { Mutex::new(Vec::new()) }; 2];

/// Since the last frame-rate line: fills and copies done on the card, their
/// bytes, submissions that waited instead, refused by a check, and fills that read where a
/// copy at its place ahead of them takes its bytes from ([`read_behind_placed`]).
static DONE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Builds a compact sorted per-list bitset `Vec<(list_ptr, Vec<u64>)>` from
/// `(list_ptr, step_idx)` pairs, merging entries when the same list appears
/// multiple times in a submission.
fn build_taken_steps(entries: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, Vec<u64>)> {
    let mut out: Vec<(usize, Vec<u64>)> = Vec::new();
    for (ptr, step_idx) in entries {
        let bits = match out.last_mut() {
            Some((last_ptr, bits)) if *last_ptr == ptr => bits,
            _ => match out.iter_mut().find(|(p, _)| *p == ptr) {
                Some((_, bits)) => bits,
                None => {
                    out.push((ptr, Vec::new()));
                    &mut out.last_mut().unwrap().1
                }
            },
        };
        let word = step_idx / 64;
        if word >= bits.len() {
            bits.resize(word + 1, 0);
        }
        bits[word] |= 1u64 << (step_idx & 63);
    }
    out.sort_unstable_by_key(|(ptr, _)| *ptr);
    out
}

fn taken_steps_has(steps: &[(usize, Vec<u64>)], ptr: usize, step_idx: usize) -> bool {
    let Ok(idx) = steps.binary_search_by_key(&ptr, |&(p, _)| p) else {
        return false;
    };
    steps[idx]
        .1
        .get(step_idx / 64)
        .is_some_and(|&w| (w >> (step_idx & 63)) & 1 != 0)
}

/// What [`Host::card_steps`] took off a submission: the list that does it,
/// for the submission to run first, and the steps the CPU leaves out (sorted
/// by list address, packed as a bitset of step indices per list).
pub(super) struct Taken {
    own: Own,
    steps: Vec<(usize, Vec<u64>)>,
    copied: Vec<(Arc<Shadow>, usize, usize)>,
    /// Joined title-memory ranges read directly from `in_place()` shadows by
    /// `own.list`, used as a WAR guard against subsequent CPU writes.
    in_place_reads: Vec<(usize, usize)>,
    /// Highest fence value per engine (`[Direct, Compute]`) among in-flight
    /// writers overlapped by `own.list`'s reads/writes (`two_queues::place_real`).
    dep_fence: [u64; 2],
}

impl Taken {
    pub(super) fn list(&self) -> &HostList {
        &self.own.list
    }

    /// Whether step `i` of `list` is done by this.
    pub(super) fn takes(&self, list: &HostList, i: usize) -> bool {
        taken_steps_has(&self.steps, std::ptr::from_ref(list) as usize, i)
    }

    fn copied(&self, engine: two_queues::Engine, fence: u64) -> impl Iterator<Item = Writer> {
        let mut fences = [0u64; 2];
        fences[engine as usize] = fence;
        self.copied.iter().map(move |(shadow, from, to)| Writer {
            shadow: Some(shadow.clone()),
            from: *from,
            to: *to,
            copy: true,
            fences,
        })
    }

    /// Highest fence value on the *other* engine that `own.list` depends on
    /// (`0` if all overlapped in-flight writers ran on `engine`).
    pub(super) fn wait_other(&self, engine: two_queues::Engine) -> u64 {
        let other = match engine {
            two_queues::Engine::Direct => two_queues::Engine::Compute,
            two_queues::Engine::Compute => two_queues::Engine::Direct,
        };
        self.dep_fence[other as usize]
    }

    /// Title-memory ranges written by `Does::Copy` ops on `own.list` (including
    /// `in_place` destinations whose `gpu_writes()` is a no-op).
    pub(super) fn copied_ranges(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.copied.iter().map(|&(_, from, to)| (from, to))
    }

    /// Title-memory ranges read directly via `in_place()` shadows on `own.list`.
    pub(super) fn in_place_reads(&self) -> &[(usize, usize)] {
        &self.in_place_reads
    }

    /// The submission has run and landed: the list and its buffer are free.
    pub(super) fn landed(self) {
        // The host copies its steps held go; its commands stay until the
        // next use resets it.
        let slot = usize::from(self.own.list.is_compute());
        drop(std::mem::take(&mut *self.own.list.deferred()));
        self.own.list.step_kinds.store(0, Ordering::Relaxed);
        POOL[slot].lock().unwrap_or_else(|e| e.into_inner()).push(self.own);
    }
}

/// Result of [`Host::card_steps`]: steps taken onto the card, submission
/// already unblocked against in-flight writes (sparing a duplicate
/// `late_blocked` scan), or refused / disabled so `late_blocked` handles it.
#[allow(clippy::large_enum_variant)]
pub(super) enum Outcome {
    Taken(Taken),
    Unblocked,
    Refused,
}

impl Host {
    /// With flights in the air: if what keeps `runs` from being prepared
    /// now is reads of title memory that can all be done on the card
    /// ([`stage`]), the list that does them. Under the submission lock.
    pub(super) fn card_steps(&self, runs: &[&HostList], compute: bool) -> Outcome {
        if stage() == 0 || !relay_exact() {
            return Outcome::Refused;
        }
        // By the kinds of the lists' steps (every step noted with its kind),
        // before the line is looked at: steps that none of the looks below
        // look at keep nothing back.
        let blocking = runs.iter().any(|l| l.has_steps(SCAN_BLOCKING));
        if !blocking && !runs.iter().any(|l| l.has_steps(COPIED_READ_STEPS | WAR_STEPS)) {
            return Outcome::Unblocked;
        }
        // `VICTORY_PORT_CARD_COPIES`: the title's buffer copies out of in-place memory, which the
        // skinning passes of flights in the air may still write ([`crate::port::card_copies`]).
        let port_wanted = crate::port::card_copies() && super::in_place_reads_on_cpu(runs, 1);
        let (written, copies, in_place_reads, port_air) = {
            let line = line();
            let port_air = port_wanted && (line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_))));
            if line.written.is_empty() && line.in_place_reads.is_empty() && !port_air {
                return Outcome::Unblocked;
            }
            // (The ranges shared, not copied; the copies sorted outside the
            // lock.)
            (line.written.clone(), copied_spans(&line, runs), line.in_place_reads.clone(), port_air)
        };
        let copies = Copies::new(copies);
        // Without a step it can find blocked by flights the scan finds
        // nothing.
        if (written.is_empty() && !port_air) || !blocking {
            return if copied_read(&copies, runs) || war_blocked(&in_place_reads, runs) {
                Outcome::Refused
            } else {
                Outcome::Unblocked
            };
        }
        let allow_direct = !crate::picked::on() && !two_queues::on();
        let scan = scan_runs(&written, runs, true, allow_direct, &copies, &in_place_reads, port_air);
        if !scan.blocked {
            return if scan.copied_read || scan.war_blocked {
                Outcome::Refused
            } else {
                Outcome::Unblocked
            };
        }
        let taken = if scan.copied_read {
            Err("a copy done on the card is read through another host copy")
        } else {
            self.take_steps(&written, &in_place_reads, runs, scan, allow_direct, compute)
        };
        match taken {
            Ok(Some(taken)) => Outcome::Taken(taken),
            Ok(None) => Outcome::Refused,
            Err(why) => {
                DONE[3].fetch_add(1, Ordering::Relaxed);
                count_refusal(why);
                #[cfg(feature = "diagnostics")]
                refused(why);
                let _ = why;
                Outcome::Refused
            }
        }
    }

    fn take_steps(
        &self,
        written: &[(usize, usize)],
        in_place_reads: &[(usize, usize)],
        runs: &[&HostList],
        mut scan: RunsScan,
        allow_direct: bool,
        compute: bool,
    ) -> Result<Option<Taken>, &'static str> {
        let mut spent = crate::timeline::span("steps on the card: chosen");
        let by_source = placed_reads() && read_behind_placed(&mut scan.does, written) > 0;
        let chosen = plan(&scan.does, stage(), placed_order() || by_source, &mut None)?;
        if chosen.is_empty() {
            return Ok(None);
        }
        if scan.placed_waits_yes {
            return Err("a copy at its place reads what flights write on the CPU");
        }
        if placed_read_on_cpu(&scan.does, written) {
            return Err(PLACED_READER);
        }
        if let Some(why) = has_war_conflict(&scan.does, &chosen, in_place_reads) {
            return Err(why);
        }
        spent.next("steps on the card: what holds their bytes");
        let mut sub_writes: Vec<(usize, usize)> = Vec::new();
        if allow_direct {
            for &(i, _) in &chosen {
                if let Does::Copy { dst, len, .. } = scan.does[i]
                    && len > 0
                {
                    scan.raw_writes.push((dst, dst.saturating_add(len)));
                }
            }
            if !scan.raw_writes.is_empty() {
                join_ranges(&mut sub_writes, scan.raw_writes);
            }
        }
        let has_chosen_copy = chosen.iter().any(|&(i, _)| matches!(scan.does[i], Does::Copy { .. }));
        let refreshes = if has_chosen_copy {
            collect_refreshes(runs)
        } else {
            Vec::new()
        };
        let all = {
            let line = line();
            let mut all = writers(&line.line);
            all.extend(line.landing.iter().map(|w| Writer {
                shadow: w.shadow.clone(),
                ..*w
            }));
            all
        };
        // (Sorted outside the lock the landing thread takes too.)
        let mut writer_index = WriterIndex::new(all);
        let mut ops: Vec<Op> = Vec::with_capacity(chosen.len());
        // The places read (host copy, address, bytes, level): where in the
        // buffer between their bytes are.
        let mut places: HashMap<(usize, usize, usize, u32), u64> = HashMap::default();
        let mut room = MappedPages::new();
        let mut end = 0u64;
        let mut fill_cursor = 0usize;
        for &(i, level) in &chosen {
            let Some(((src, _), (dst, _))) = reads_writes(&scan.does[i]) else {
                continue;
            };
            let (Does::Copy { len, .. } | Does::Fill { len, .. }) = scan.does[i] else {
                continue;
            };
            if len == 0 {
                return Err("nothing to read");
            }
            let fill_target = if matches!(scan.does[i], Does::Fill { .. }) {
                while fill_cursor < scan.fill_tos.len() && scan.fill_tos[fill_cursor].0 < i {
                    fill_cursor += 1;
                }
                if fill_cursor < scan.fill_tos.len() && scan.fill_tos[fill_cursor].0 == i {
                    match scan.fill_tos[fill_cursor].1.take() {
                        Some(target) => Some(target),
                        None => continue,
                    }
                } else {
                    continue;
                }
            } else {
                None
            };
            let from = writer_index.holder(src, src + len)?;
            if let Some(FillTo::Slot(heap, index)) = fill_target
                && direct_view_fits(
                    level,
                    len,
                    from.carded(),
                    from.in_place(),
                    from.gpu(src as u64),
                    from.offset(src as u64),
                    from.width(),
                    src,
                    &sub_writes,
                    allow_direct,
                )
            {
                if !room.all_mapped(src, src + len) {
                    return Err("not all of what it reads is mapped");
                }
                ops.push(Op {
                    from: (from, src),
                    len,
                    at: 0,
                    level,
                    to: To::DirectSlot(heap, index),
                    first: false,
                });
                continue;
            }
            let place = (Arc::as_ptr(&from) as usize, src, len, level);
            // (An op follows each place taken, or the plan is refused: the
            // first op of a place is the one that took it.)
            let (at, first) = match places.entry(place) {
                std::collections::hash_map::Entry::Occupied(taken) => (*taken.get(), false),
                std::collections::hash_map::Entry::Vacant(free) => {
                    if end + len as u64 > BETWEEN {
                        return Err("too much at once");
                    }
                    if !room.all_mapped(src, src + len) {
                        return Err("not all of what it reads is mapped");
                    }
                    let at = end;
                    end = (end + len as u64).next_multiple_of(256);
                    free.insert(at);
                    (at, true)
                }
            };
            let to = match scan.does[i] {
                Does::Copy { .. } => {
                    let to = writer_index.holder(dst, dst + len)?;
                    if elsewhere_refreshes(&refreshes, Arc::as_ptr(&to) as usize, dst, dst + len) {
                        return Err("another host copy of what it writes is read");
                    }
                    if !room.all_mapped(dst, dst + len) {
                        return Err("not all of what it writes is mapped");
                    }
                    // What the steps behind it read of it is in that host
                    // copy, or nowhere.
                    writer_index.push(Writer {
                        shadow: Some(to.clone()),
                        from: dst,
                        to: dst + len,
                        copy: true,
                        fences: [0; 2],
                    });
                    To::Copy(to, dst)
                }
                _ => match fill_target {
                    Some(FillTo::Slot(heap, index)) => To::Slot(heap, index),
                    Some(FillTo::Buffer(buffer)) => To::Buffer(buffer),
                    None => continue,
                },
            };
            ops.push(Op {
                from: (from, src),
                len,
                at,
                level,
                to,
                first,
            });
        }
        spent.next("steps on the card: the list");
        let Some(own) = self.own_list(compute) else {
            return Err("no host list or buffer for it");
        };
        // First every refresh, then the writes: the bytes compared with are
        // the title's. (One step for each host copy, over all that is read of
        // it: a flush brings a copy up to date from the first range asked for
        // to the last, whatever the steps.)
        let spans = refresh_spans(ops.iter().flat_map(|op| {
            let to = match &op.to {
                To::Copy(to, dst) => Some((to, *dst, *dst + op.len)),
                _ => None,
            };
            std::iter::once((&op.from.0, op.from.1, op.from.1 + op.len)).chain(to)
        }));
        for (shadow, from, to) in spans.into_values() {
            if shadow.in_place() {
                own.list.keep_shadow(&shadow);
            } else {
                shadow.refresh(&own.list, from as u64, (to - from) as u64);
            }
        }
        let mut copied = Vec::new();
        let mut own_in_place_reads = Vec::new();
        for op in &ops {
            if op.from.0.in_place() {
                own_in_place_reads.push((op.from.1, op.from.1 + op.len));
            }
            if let To::Copy(to, dst) = &op.to {
                to.gpu_writes(&own.list, *dst as u64, op.len as u64);
                copied.push((to.clone(), *dst, *dst + op.len));
            }
        }
        if !own_in_place_reads.is_empty() {
            join_ranges(&mut own_in_place_reads, std::iter::empty());
        }
        #[cfg(feature = "diagnostics")]
        own.list.note_op(|| format!("{} copies of title memory done on the card, {end} bytes (VICTORY_CARD_STEPS)", ops.len()));
        let has_direct_slots = ops.iter().any(|op| matches!(op.to, To::DirectSlot(..)));
        let levels = ops.iter().map(|op| op.level).max().unwrap_or(0);
        let mut between_state = D3D12_RESOURCE_STATE_COMMON;
        for level in 0..=levels {
            let mut reads = Vec::new();
            let mut writes = Vec::new();
            for op in ops.iter().filter(|op| op.level == level) {
                if matches!(op.to, To::DirectSlot(..)) {
                    continue;
                }
                let len = op.len as u64;
                let read = (&op.from.0.buffer, op.from.0.offset(op.from.1 as u64), op.at, len);
                // (Each place once.)
                if op.first {
                    reads.push(read);
                }
                match &op.to {
                    To::Copy(to, dst) => writes.push((&to.buffer, to.offset(*dst as u64), op.at, len)),
                    To::Buffer(buffer) => writes.push((buffer, 0, op.at, len)),
                    To::Slot(..) | To::DirectSlot(..) => {}
                }
            }
            record(
                level == 0,
                level == 0 && has_direct_slots,
                self,
                &own.list,
                &own.between,
                &mut between_state,
                &reads,
                &writes,
            );
        }
        own.list.close();
        // SAFETY: a live buffer.
        let gpu = if end > 0 { unsafe { own.between.GetGPUVirtualAddress() } } else { 0 };
        spent.next("steps on the card: the slots");
        // (11,000 slots a frame in a street, two descriptors each: on
        // several threads, a slot always on the same one, in the steps'
        // order, partitioned upfront to avoid O(parts * ops) scanning.)
        let parts = if ops.len() < 256 { 1 } else { 8 };
        let mut buckets: Vec<Vec<(usize, u32, &ID3D12Resource, u64, u64, u32)>> = vec![Vec::new(); parts];
        for op in &ops {
            match &op.to {
                To::Slot(heap, index) => {
                    buckets[*index as usize / 4 % parts].push((
                        *heap,
                        *index,
                        &own.between,
                        gpu,
                        gpu + op.at,
                        op.len as u32,
                    ));
                }
                To::DirectSlot(heap, index) => {
                    let slot_gpu = op.from.0.gpu(op.from.1 as u64);
                    let base_gpu = slot_gpu - op.from.0.offset(op.from.1 as u64);
                    buckets[*index as usize / 4 % parts].push((
                        *heap,
                        *index,
                        &op.from.0.buffer,
                        base_gpu,
                        slot_gpu,
                        op.len as u32,
                    ));
                }
                To::Copy(..) | To::Buffer(_) => {}
            }
        }
        crate::land::each_under(parts, &|part| {
            // (A heap that is gone: nothing can read the slot.)
            crate::descriptor::constant_slots(&buckets[part]);
        });
        let copies = ops.iter().filter(|op| matches!(op.to, To::Copy(..))).count();
        DONE[0].fetch_add((ops.len() - copies) as u64, Ordering::Relaxed);
        DONE[1].fetch_add(copies as u64, Ordering::Relaxed);
        DONE[2].fetch_add(ops.iter().map(|op| op.len as u64).sum(), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        noted(&ops);
        spent.end();
        Ok(Some(Taken {
            own,
            steps: build_taken_steps(chosen.iter().map(|&(i, _)| {
                let (list_idx, step_idx) = scan.steps[i];
                (std::ptr::from_ref::<HostList>(runs[list_idx]) as usize, step_idx)
            })),
            copied,
            in_place_reads: own_in_place_reads,
            dep_fence: writer_index.dep_fence,
        }))
    }

    /// A list of ours open for recording, and its buffer.
    fn own_list(&self, compute: bool) -> Option<Own> {
        let compute = compute && two_queues::real();
        let slot = usize::from(compute);
        let pooled = POOL[slot].lock().unwrap_or_else(|e| e.into_inner()).pop();
        if let Some(own) = pooled {
            own.list.reset();
            return Some(own);
        }
        let between = self.uav_buffer(BETWEEN)?;
        name(&between, || "copies of title memory on the card".into());
        let list = self.new_list_typed(compute).ok()?;
        Some(Own { list, between })
    }
}

/// Diagnostics: the copies and fills done on the card since the last
/// frame-rate line, by bytes, host copy read and host copy written (start
/// and length; zeros for a fill): how many, and the last title addresses.
#[cfg(feature = "diagnostics")]
type Noted = std::collections::HashMap<(usize, (u64, u64), (u64, u64)), (u64, usize, usize)>;
#[cfg(feature = "diagnostics")]
static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn noted(ops: &[Op]) {
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Default::default);
    for op in ops {
        let (to, dst) = match &op.to {
            To::Copy(to, dst) => (to.span(), *dst),
            To::Slot(..) | To::DirectSlot(..) | To::Buffer(_) => ((0, 0), 0),
        };
        let e = noted.entry((op.len, op.from.0.span(), to)).or_default();
        *e = (e.0 + 1, op.from.1, dst);
    }
}

/// Why submissions were refused since the last line, and how often (few a frame: a list is enough).
static REFUSALS: std::sync::Mutex<Vec<(&'static str, u32)>> = std::sync::Mutex::new(Vec::new());

fn count_refusal(why: &'static str) {
    let mut all = REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
    match all.iter_mut().find(|(w, _)| std::ptr::eq(*w, why)) {
        Some((_, n)) => *n += 1,
        None => all.push((why, 1)),
    }
}

/// For the frame-rate line.
pub(super) fn log(frames: f64) {
    if stage() == 0 {
        return;
    }
    let refusals = std::mem::take(&mut *REFUSALS.lock().unwrap_or_else(|e| e.into_inner()));
    if !refusals.is_empty() {
        let all: Vec<String> = refusals.iter().map(|(why, n)| format!("{:.2} {why}", f64::from(*n) / frames)).collect();
        tracing::info!("submissions refused for the card's steps, per frame: {}", all.join("; "));
    }
    let d: Vec<f64> = DONE.iter().map(|d| d.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "steps done on the card instead of waiting for flights, per frame (VICTORY_CARD_STEPS={}): {:.2} fills, {:.2} buffer \
         copies, {:.1} KB; {:.2} submissions refused and waited; {:.2} fills read where a copy at its place takes its bytes \n         from (VICTORY_PLACED_READS)",
        stage(),
        d[0],
        d[1],
        d[2] / 1024.0,
        d[3],
        d[4],
    );
    #[cfg(feature = "diagnostics")]
    {
        let noted = NOTED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut noted: Vec<_> = noted.into_iter().collect();
        noted.sort_unstable_by_key(|(_, e)| std::cmp::Reverse(e.0));
        for ((len, from, to), (n, src, dst)) in noted.into_iter().take(5) {
            let n = n as f64 / frames;
            if to.1 == 0 {
                tracing::info!("done on the card, per frame: {n:.2} fills of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x})", from.0, from.1);
            } else {
                tracing::info!(
                    "done on the card, per frame: {n:.2} copies of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x}) \
                     to that of {:#x}+{:#x} (last {dst:#x})",
                    from.0,
                    from.1,
                    to.0,
                    to.1
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(dst: usize, src: usize, len: usize, asked: bool) -> Does {
        Does::Copy { dst, src, len, asked }
    }

    fn fill(src: usize, len: usize, asked: bool) -> Does {
        Does::Fill { src, len, asked, to: true }
    }

    fn stuck(src: usize, len: usize) -> Does {
        Does::Fill { src, len, asked: false, to: false }
    }

    /// What is done on the card, as (place, level), in stage 2.
    fn planned(does: &[Does]) -> Vec<(usize, u32)> {
        plan(does, 2, true, &mut None).unwrap()
    }

    /// Only what is asked for is taken, all of it, and a step that stands
    /// in none of their ways stays where it is.
    #[test]
    fn steps_apart_from_one_another_are_taken() {
        let does = [
            copy(1000, 5000, 100, false),
            fill(2000, 64, true),
            Does::Refresh { shadow: 1, from: 0, to: 9000 },
            copy(3000, 6000, 100, true),
            fill(1000, 64, false),
            Does::Read { from: 3100, to: 4000, asked: false },
            stuck(3100, 5),
        ];
        assert_eq!(planned(&does), [(1, 0), (3, 0)]);
        // Two fills of the same bytes.
        assert_eq!(plan(&[fill(0, 64, true), fill(32, 64, true)], 1, true, &mut None), Ok(vec![(0, 0), (1, 0)]));
        assert_eq!(plan(&[fill(0, 64, false)], 1, true, &mut None), Ok(vec![]));
        // Ends that touch are apart.
        let does = [
            copy(1000, 5000, 100, true),
            copy(900, 9000, 100, false),
            copy(1100, 9000, 5, false),
            copy(4900, 9000, 100, false),
        ];
        assert_eq!(planned(&does), [(0, 0)]);
    }

    /// What depends on a taken step, or it on it, is taken too, on the level
    /// the order of the steps asks for.
    #[test]
    fn steps_that_depend_on_one_another_are_taken_in_order() {
        let taken = copy(1000, 5000, 100, true);
        // Reads what it writes, behind and ahead of it.
        assert_eq!(planned(&[taken, fill(1099, 64, false)]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[fill(1099, 64, false), taken]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(7000, 1050, 10, false)]), [(0, 0), (1, 1)]);
        // Writes what it reads, and what it writes.
        assert_eq!(planned(&[copy(5099, 9000, 1, false), taken]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(5099, 9000, 1, false)]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(999, 9000, 2, false)]), [(0, 0), (1, 1)]);
        // The same list twice.
        assert_eq!(planned(&[taken, taken]), [(0, 0), (1, 1)]);
        // A chain, with steps apart from it in between, and two fills of one
        // copy on one level.
        let does = [
            copy(8000, 7000, 50, false),
            taken,
            copy(2000, 1010, 20, false),
            fill(90_000, 10, false),
            fill(2000, 20, false),
            fill(2010, 20, true),
            copy(1000, 2005, 5, false),
            fill(1000, 100, false),
        ];
        assert_eq!(planned(&does), [(1, 0), (2, 1), (4, 2), (5, 2), (6, 2), (7, 3)]);
        // A fill is in nobody's way.
        assert_eq!(planned(&[taken, fill(5000, 100, false)]), [(0, 0)]);
        // A copy ahead that a taken one only shares its source with.
        assert_eq!(planned(&[copy(7000, 5000, 10, false), taken]), [(1, 0)]);
    }

    /// A copy at its place in a list is in the way of what reads or writes its
    /// bytes behind it, not of what did ahead of it.
    #[test]
    fn copies_at_their_place_stand_in_the_way_of_what_is_behind_them() {
        let placed = Does::Placed { dst: 2000, src: 3000, len: 64 };
        let behind = |does: &[Does]| {
            let mut found = None;
            let refused = plan(does, 2, true, &mut found);
            assert!(refused.is_ok() || found.is_some() && refused == Err(BEHIND_PLACED));
            assert_eq!(plan(does, 2, false, &mut None).is_err(), does.len() > 1 && !matches!(does, [_, Does::Fill { src: 5000, .. }]));
            found
        };
        assert_eq!(behind(&[fill(2032, 64, true), placed]), None);
        assert_eq!(behind(&[placed, fill(2032, 64, true)]), Some((0, 1)));
        assert_eq!(behind(&[placed, fill(5000, 64, true)]), None);
        assert_eq!(behind(&[fill(2000, 8, true), placed, fill(2000, 8, true)]), Some((1, 2)));
        // One that writes what it copies from, and one that writes over it.
        assert_eq!(behind(&[copy(3000, 5000, 8, true), placed]), None);
        assert_eq!(behind(&[placed, copy(3000, 5000, 8, true)]), Some((0, 1)));
        assert_eq!(behind(&[copy(2060, 5000, 8, true), placed]), None);
        assert_eq!(behind(&[placed, copy(2060, 5000, 8, true)]), Some((0, 1)));
    }

    /// Whatever the steps, done level by level (in a level every read
    /// before every write) they read and leave what they read and leave one
    /// after the other, the CPU's steps ahead of all of them.
    #[test]
    fn levels_do_what_the_order_does() {
        let mut seed = 12345u32;
        let mut random = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) % n
        };
        let (mut done, mut refused) = (0, 0);
        for _ in 0..4000 {
            let does: Vec<Does> = (0..2 + random(9))
                .map(|_| {
                    let (at, other, len) = (random(60) as usize, random(60) as usize, 1 + random(8) as usize);
                    let asked = random(4) == 0;
                    match random(8) {
                        0..4 => copy(at, other, len, asked),
                        4..6 => fill(at, len, asked),
                        6 => stuck(at, len),
                        _ => Does::Read { from: at, to: at + len, asked: false },
                    }
                })
                .collect();
            let Ok(chosen) = plan(&does, 2, true, &mut None) else {
                refused += 1;
                continue;
            };
            done += 1;
            let start: Vec<u32> = (0..80).collect();
            // One after the other: what each reads, and what is left.
            let mut memory = start.clone();
            let mut wanted = Vec::new();
            for d in &does {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                wanted.push(memory[from..to].to_vec());
                if let Does::Copy { dst, src, len, .. } = *d {
                    memory.copy_within(src..src + len, dst);
                }
            }
            // The CPU's, then the card's.
            let mut cpu = start.clone();
            let taken = |i: usize| chosen.iter().any(|c| c.0 == i);
            for (i, d) in does.iter().enumerate().filter(|&(i, _)| !taken(i)) {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                assert_eq!(cpu[from..to], wanted[i][..], "step {i} of {does:?}");
                if let Does::Copy { dst, src, len, .. } = *d {
                    cpu.copy_within(src..src + len, dst);
                }
            }
            let mut card = cpu.clone();
            for level in 0..=chosen.iter().map(|c| c.1).max().unwrap_or(0) {
                let of: Vec<usize> = chosen.iter().filter(|c| c.1 == level).map(|c| c.0).collect();
                let before = card.clone();
                for i in of {
                    let ((from, to), (dst, _)) = reads_writes(&does[i]).unwrap();
                    assert_eq!(before[from..to], wanted[i][..], "step {i} of {does:?}: {chosen:?}");
                    if matches!(does[i], Does::Copy { .. }) {
                        card[dst..dst + to - from].copy_from_slice(&before[from..to]);
                    }
                }
            }
            assert_eq!(card, memory, "{does:?}: {chosen:?}");
        }
        assert!(done > 500 && refused > 100, "{done} {refused}");
    }

    /// What cannot be done on the card refuses the lot, where it stands in
    /// the way.
    #[test]
    fn a_fill_behind_a_copy_at_its_place_reads_where_the_copy_does() {
        let fill = |src| Does::Fill { src, len: 0x100, asked: true, to: true };
        let mut does = vec![
            fill(0x1000),
            Does::Placed { dst: 0x1000, src: 0x9000, len: 0x200 },
            fill(0x1080),
            fill(0x1180),
        ];
        // Ahead of the copy: as it was. Behind it and inside: from the source. Partly outside: as it was.
        assert_eq!(read_behind_placed(&mut does, &[(0x1000, 0x1200)]), 1);
        assert!(matches!(does[0], Does::Fill { src: 0x1000, .. }));
        assert!(matches!(does[2], Does::Fill { src: 0x9080, .. }));
        assert!(matches!(does[3], Does::Fill { src: 0x1180, .. }));
        // The one partly outside is still in the copy's way; without it nothing is.
        assert_eq!(plan(&does, 2, true, &mut None), Err(BEHIND_PLACED));
        does.pop();
        assert!(plan(&does, 2, true, &mut None).is_ok());
        // A buffer copy between them that writes what the fill reads: left alone.
        let mut does = vec![
            Does::Placed { dst: 0x1000, src: 0x9000, len: 0x200 },
            Does::Copy { dst: 0x1040, src: 0x5000, len: 0x80, asked: false },
            fill(0x1080),
        ];
        assert_eq!(read_behind_placed(&mut does, &[(0x1000, 0x1200)]), 0);
        // Nothing in the air writes any of it: the CPU's fill is right.
        let mut does = vec![Does::Placed { dst: 0x1000, src: 0x9000, len: 0x200 }, Does::Fill { src: 0x1080, len: 0x100, asked: false, to: true }];
        assert_eq!(read_behind_placed(&mut does, &[(0x4000, 0x5000)]), 0);
        // Two copies in a row: the bytes are followed back through both.
        let mut does = vec![
            Does::Placed { dst: 0x9000, src: 0x7000, len: 0x200 },
            Does::Placed { dst: 0x1000, src: 0x9000, len: 0x200 },
            fill(0x1080),
        ];
        assert_eq!(read_behind_placed(&mut does, &[(0x1000, 0x1200)]), 1);
        assert!(matches!(does[2], Does::Fill { src: 0x7080, .. }));
    }

    #[test]
    fn placed_read_on_cpu_only_refuses_readers_strictly_after_placed() {
        let written = [(0x1000usize, 0x1200usize)];
        let placed = Does::Placed { dst: 0x1000, src: 0x9000, len: 0x200 };

        // (a) Reads and fills ahead of `Placed` (`i < p`) overlap `Placed.to`
        // before the copy runs and must NOT trigger a refusal; a fill behind
        // `Placed` rewritten by `read_behind_placed` reads `Placed.src` and is
        // allowed too.
        let mut does = vec![
            Does::Read { from: 0x1000, to: 0x1080, asked: false },
            fill(0x1040, 0x40, true),
            placed,
            fill(0x1080, 0x100, true),
        ];
        assert_eq!(read_behind_placed(&mut does, &written), 1);
        assert!(!placed_read_on_cpu(&does, &written));

        // (b) A `Does::Read` strictly after `Placed` (`i > p`) overlapping `to`
        // MUST be refused.
        assert!(placed_read_on_cpu(
            &[placed, Does::Read { from: 0x1100, to: 0x1180, asked: false }],
            &written,
        ));
        // Untaken CPU copy, untaken fill (`to: false` or partially outside), and
        // a subsequent `Does::Placed` chaining off `to` after `p` MUST be refused.
        assert!(placed_read_on_cpu(&[placed, copy(0x5000, 0x1040, 0x40, false)], &written));
        assert!(placed_read_on_cpu(&[placed, stuck(0x1040, 0x40)], &written));
        assert!(placed_read_on_cpu(&[placed, fill(0x1180, 0x100, false)], &written));
        assert!(placed_read_on_cpu(
            &[placed, Does::Placed { dst: 0x6000, src: 0x1080, len: 0x80 }],
            &written,
        ));
        // Disjoint read after `p`, or `Placed` untouched by `written`, is allowed.
        assert!(!placed_read_on_cpu(
            &[placed, Does::Read { from: 0x2000, to: 0x2100, asked: false }],
            &written,
        ));
        assert!(!placed_read_on_cpu(
            &[placed, Does::Read { from: 0x1000, to: 0x1100, asked: false }],
            &[(0x4000, 0x5000)],
        ));
    }

    #[test]
    fn placed_order_and_reads_default_on_and_respect_zero() {
        use std::ffi::OsStr;
        assert!(switch_default_on(None));
        assert!(switch_default_on(Some(OsStr::new("1"))));
        assert!(!switch_default_on(Some(OsStr::new("0"))));
        if std::env::var_os("VICTORY_PLACED_ORDER").as_deref() != Some(OsStr::new("0")) {
            assert!(placed_order());
        }
        if std::env::var_os("VICTORY_PLACED_READS").as_deref() != Some(OsStr::new("0")) {
            assert!(placed_reads());
        }
    }

    #[test]
    fn steps_in_the_way_are_refused() {
        let taken = copy(1000, 5000, 100, true);
        assert!(plan(&[taken, Does::Run], 2, true, &mut None).is_err());
        // A texture that itself waits for flights; a fill that cannot be
        // taken but waits.
        assert!(plan(&[taken, Does::Read { from: 1, to: 2, asked: true }], 2, true, &mut None).is_err());
        assert!(plan(&[Does::Fill { src: 1, len: 1, asked: true, to: false }], 2, true, &mut None).is_err());
        // Reads on the CPU of what it writes: behind it, not ahead of it.
        for read in [Does::Read { from: 900, to: 1001, asked: false }, stuck(1050, 3)] {
            assert!(plan(&[taken, read], 2, true, &mut None).is_err(), "{read:?} behind");
            assert_eq!(planned(&[read, taken]), [(1, 0)], "{read:?} ahead");
        }
        // Also of what is taken along.
        assert!(plan(&[taken, copy(3000, 1000, 10, false), stuck(3005, 1)], 2, true, &mut None).is_err());
        // Into itself, and copies without stage 2.
        assert!(plan(&[copy(1000, 1050, 100, true)], 2, true, &mut None).is_err());
        assert!(plan(&[taken], 1, true, &mut None).is_err());
        assert!(plan(&[fill(1000, 4, true), copy(1000, 5000, 100, false)], 1, true, &mut None).is_err());
    }

    #[test]
    fn direct_view_checks_alignment_bounds_and_writes() {
        let writes = [(0x2000usize, 0x2200usize)];
        // Aligned carded shadow outside writes fits.
        assert!(direct_view_fits(0, 480, true, false, 0x10_0000, 0x100, 4096, 0x1000, &writes, true));
        // Non-zero level, non-carded, in-place, or disallowed fail.
        assert!(!direct_view_fits(1, 480, true, false, 0x10_0000, 0x100, 4096, 0x1000, &writes, true));
        assert!(!direct_view_fits(0, 480, false, false, 0x10_0000, 0x100, 4096, 0x1000, &writes, true));
        assert!(!direct_view_fits(0, 480, true, true, 0x10_0000, 0x100, 4096, 0x1000, &writes, true));
        assert!(!direct_view_fits(0, 480, true, false, 0x10_0000, 0x100, 4096, 0x1000, &writes, false));
        // Unaligned GPU address or rounded CBV size past buffer width fail.
        assert!(!direct_view_fits(0, 480, true, false, 0x10_0010, 0x110, 4096, 0x1000, &writes, true));
        assert!(!direct_view_fits(0, 300, true, false, 0x10_0000, 3840, 4096, 0x1000, &writes, true));
        // Overlap with a submission write within the 256-aligned CBV tail fails.
        assert!(!direct_view_fits(0, 128, true, false, 0x10_0000, 0x100, 4096, 0x1f80, &writes, true));
        // Disjoint just before the write succeeds.
        assert!(direct_view_fits(0, 128, true, false, 0x10_0000, 0x100, 4096, 0x1f00, &writes, true));
    }

    #[test]
    fn a_refresh_of_another_host_copy_is_seen() {
        let does = [Does::Refresh { shadow: 7, from: 100, to: 200 }];
        assert!(!elsewhere(&does, 7, 100, 200));
        assert!(elsewhere(&does, 8, 199, 300));
        assert!(!elsewhere(&does, 8, 200, 300));
    }

    /// A value written behind a flight, or a read-back, is in no host copy
    /// before it lands.
    #[test]
    fn what_no_host_copy_holds_is_refused() {
        let writers = [Writer { shadow: None, from: 100, to: 108, copy: false, fences: [0; 2] }];
        assert!(holder(&writers, 104, 120).is_err());
    }

    /// Numbers for the tests that compare with what was done before.
    struct Random(u64);

    impl Random {
        fn below(&mut self, n: u64) -> u64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) % n
        }

        fn at(&mut self, n: u64) -> usize {
            self.below(n) as usize
        }
    }

    /// [`plan`] as it was before it left out the looks that find nothing:
    /// what the tests hold the plan to.
    fn plan_before(does: &[Does], stage: u32, by_order: bool, behind: &mut Option<(usize, usize)>) -> Result<Vec<(usize, u32)>, &'static str> {
        let takes = |d: &Does| match *d {
            Does::Copy { .. } if stage < 2 => Err("a buffer copy (VICTORY_CARD_STEPS=2 does it on the card)"),
            Does::Fill { to: false, .. } => Err("a fill of memory the card cannot be given the bytes of"),
            _ => Ok(()),
        };
        let mut taken = vec![false; does.len()];
        let mut taken_count = 0usize;
        let (mut read, mut written) = (Vec::new(), Vec::new());
        let mut more = Vec::new();
        for (i, d) in does.iter().enumerate() {
            match *d {
                Does::Run => return Err("a step of ours runs"),
                Does::Read { asked: true, .. } => return Err("a texture reads it"),
                Does::Copy { asked: true, .. } | Does::Fill { asked: true, .. } => more.push(i),
                _ => {}
            }
        }
        while !more.is_empty() {
            let (mut reads, mut writes) = (Vec::new(), Vec::new());
            for i in std::mem::take(&mut more) {
                takes(&does[i])?;
                if !taken[i] {
                    taken[i] = true;
                    taken_count += 1;
                }
                if let Some((r, w)) = reads_writes(&does[i]) {
                    if w.0 < w.1 {
                        if meet(r, w) {
                            return Err("a copy onto itself");
                        }
                        writes.push(w);
                    }
                    reads.push(r);
                }
            }
            join_ranges(&mut read, reads);
            if !writes.is_empty() {
                join_ranges(&mut written, writes);
            }
            if taken_count > MOST {
                return Err("too many steps depend on it");
            }
            for (i, d) in does.iter().enumerate() {
                if taken[i] || matches!(d, Does::Fill { to: false, .. }) {
                    continue;
                }
                if let Some((r, w)) = reads_writes(d)
                    && (touched(&written, r) || touched(&written, w) || touched(&read, w))
                {
                    more.push(i);
                }
            }
        }
        for (p, d) in does.iter().enumerate() {
            if let Does::Placed { dst, src, len } = *d
                && (touched(&read, (dst, dst + len)) || touched(&written, (dst, dst + len)) || touched(&written, (src, src + len)))
            {
                let (to, from) = ((dst, dst + len), (src, src + len));
                let in_the_way = |i: usize| {
                    reads_writes(&does[i]).is_some_and(|(r, w)| meet(r, to) || w.0 < w.1 && (meet(w, to) || meet(w, from)))
                };
                let found = (p + 1..does.len()).find(|&i| taken[i] && in_the_way(i));
                *behind = found.map(|i| (p, i));
                if !by_order || found.is_some() {
                    return Err(BEHIND_PLACED);
                }
            }
        }
        let order: Vec<usize> = (0..does.len()).filter(|&i| taken[i]).collect();
        let mut behind: Vec<(usize, usize)> = Vec::new();
        for (i, d) in does.iter().enumerate() {
            if taken[i] {
                if let Some((_, w)) = reads_writes(d)
                    && w.0 < w.1
                {
                    join_ranges(&mut behind, [w]);
                }
                continue;
            }
            match *d {
                Does::Read { from, to, .. } if touched(&behind, (from, to)) => {
                    return Err("a texture or expanded vertices read what it writes");
                }
                Does::Fill { src, len, .. } if touched(&behind, (src, src + len)) => {
                    return Err("a fill of memory the card cannot be given the bytes of reads what it writes");
                }
                _ => {}
            }
        }
        let mut out: Vec<(usize, u32)> = Vec::with_capacity(order.len());
        let mut copies: Vec<usize> = Vec::new();
        for &i in &order {
            let Some((r, w)) = reads_writes(&does[i]) else {
                continue;
            };
            let writes = w.0 < w.1;
            let mut level = 0;
            if writes {
                for &(j, at) in &out {
                    if at >= level
                        && let Some((jr, jw)) = reads_writes(&does[j])
                        && (meet(jw, r) || meet(jw, w) || meet(jr, w))
                    {
                        level = at + 1;
                    }
                }
            } else {
                for &k in &copies {
                    let (j, at) = out[k];
                    if at >= level
                        && let Some((_, jw)) = reads_writes(&does[j])
                        && meet(jw, r)
                    {
                        level = at + 1;
                    }
                }
            }
            if writes {
                copies.push(out.len());
            }
            out.push((i, level));
        }
        Ok(out)
    }

    /// `n` steps over `room` bytes: `kinds` 0 fills alone (the most
    /// submissions), 1 with textures and fills that cannot be taken, 2 with
    /// buffer copies, 3 with copies at their place, 4 anything (a step of
    /// ours, textures that wait).
    fn random_does(random: &mut Random, n: usize, room: u64, kinds: u64) -> Vec<Does> {
        (0..n)
            .map(|_| {
                let (at, other) = (random.at(room), random.at(room));
                let len = random.at(room / 8 + 2);
                let asked = random.below(3) == 0;
                match (kinds, random.below(24)) {
                    (0, _) | (1.., 0..12) => fill(at, len, asked),
                    (1.., 12..15) => Does::Read { from: at, to: at + len, asked: kinds >= 4 && random.below(20) == 0 },
                    (1.., 15..17) => Does::Fill { src: at, len, asked: asked && random.below(4) == 0, to: false },
                    (2.., 17..21) => copy(at, other, len, asked),
                    (3.., 21..23) => Does::Placed { dst: at, src: other, len },
                    (4.., 23) if random.below(8) == 0 => Does::Run,
                    _ => Does::Refresh { shadow: random.at(3), from: at, to: at + len },
                }
            })
            .collect()
    }

    /// Whatever the steps, the plan takes the same, in the same order and on
    /// the same levels, refuses for the same reason and names the same copy
    /// at its place, as before (in fills alone it no longer joins what they
    /// read, nor looks again for what they hold up).
    #[test]
    fn the_plan_is_what_it_was() {
        let mut random = Random(7);
        let mut seen = [0usize; 3];
        for round in 0..20_000 {
            let kinds = round % 5;
            let (n, room) = match round % 7 {
                0 => (1 + random.at(600), 1 << 20),
                _ => (1 + random.at(14), 64),
            };
            let does = random_does(&mut random, n, room, kinds as u64);
            for stage in [1, 2] {
                for by_order in [true, false] {
                    let (mut now, mut before) = (Some((usize::MAX, 0)), Some((usize::MAX, 0)));
                    let planned = plan(&does, stage, by_order, &mut now);
                    assert_eq!(planned, plan_before(&does, stage, by_order, &mut before), "{does:?} {stage} {by_order}");
                    assert_eq!(now, before, "{does:?} {stage} {by_order}");
                    seen[match &planned {
                        Ok(chosen) if chosen.is_empty() => 0,
                        Ok(_) => 1,
                        Err(_) => 2,
                    }] += 1;
                }
            }
        }
        assert!(seen.iter().all(|&n| n > 2000), "{seen:?}");
        // A frame's worth of the constant ring: thousands of fills, in order
        // and not.
        for shuffled in [false, true] {
            let mut does: Vec<Does> = (0..6000).map(|i| fill(0x10_0000 + i * 0x100, 0x1e0, i % 3 != 0)).collect();
            if shuffled {
                for i in (1..does.len()).rev() {
                    does.swap(i, random.at(i as u64 + 1));
                }
            }
            does.push(Does::Read { from: 0x9000, to: 0x9100, asked: false });
            let (mut now, mut before) = (None, None);
            assert_eq!(plan(&does, 2, true, &mut now), plan_before(&does, 2, true, &mut before));
            assert_eq!(now, before);
        }
    }

    /// Which of the copies a range meets is found as by looking at each of
    /// them: empty and upside-down ranges, ends at the edge of the address
    /// space, steps that read through a host copy and the host copy itself.
    #[test]
    fn copies_are_found_as_by_looking_at_each() {
        let mut random = Random(11);
        let near = |r: &mut Random, edge: bool| if edge { usize::MAX - r.at(80) } else { r.at(100) };
        for _ in 0..3000 {
            let edge = random.below(8) == 0;
            let spans: Vec<(usize, usize, usize)> =
                (0..random.at(12)).map(|_| (near(&mut random, edge), near(&mut random, edge), random.at(4))).collect();
            let copies = Copies::new(spans.clone());
            assert_eq!(copies.is_empty(), spans.is_empty());
            for _ in 0..40 {
                let (start, end, shadow) = (near(&mut random, edge), near(&mut random, edge), 1 + random.at(3));
                let all = |of: &dyn Fn(usize) -> bool| spans.iter().any(|&(from, to, s)| from < end && start < to && of(s));
                assert_eq!(copies.meets(start, end, |s| s != shadow), all(&|s| s != shadow), "{spans:?} {start} {end} {shadow}");
                assert_eq!(copies.meets(start, end, |_| true), all(&|_| true), "{spans:?} {start} {end}");
                if spans.is_empty() {
                    continue;
                }
                // The steps as `copied_read` looked at them before.
                let host = Step::Host(Box::new(|| {}), (start, end));
                assert_eq!(copied_step(&copies, &host), spans.iter().any(|&(from, to, _)| from < end && start < to));
                let len = end.wrapping_sub(start) % 64;
                let plane = Step::Plane((start, len), Box::new(|| {}));
                assert_eq!(
                    copied_step(&copies, &plane),
                    spans.iter().any(|&(from, to, _)| from < start.saturating_add(len) && start < to)
                );
                assert!(!copied_step(&copies, &Step::Copy(start, end, 4)));
            }
        }
    }

    /// The span of each host copy, and the order the table holds them in, as
    /// with every range entered alone.
    #[test]
    fn refresh_spans_are_what_entering_each_range_gives() {
        let mut random = Random(5);
        let copies: Vec<Arc<u32>> = (0..40).map(Arc::new).collect();
        for _ in 0..2000 {
            let kinds = 1 + random.at(40);
            let mut at = random.at(kinds as u64);
            let ranges: Vec<(&Arc<u32>, usize, usize)> = (0..random.at(300))
                .map(|_| {
                    if random.below(4) == 0 {
                        at = random.at(kinds as u64);
                    }
                    let from = random.at(1 << 16);
                    (&copies[at], from, from + 1 + random.at(512))
                })
                .collect();
            let mut alone: ByCopy<(Arc<u32>, usize, usize)> = ByCopy::default();
            for &(copy, from, to) in &ranges {
                let span = alone.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), from, to));
                (span.1, span.2) = (span.1.min(from), span.2.max(to));
            }
            let seen = |spans: ByCopy<(Arc<u32>, usize, usize)>| -> Vec<(usize, u32, usize, usize)> {
                spans.into_iter().map(|(key, (copy, from, to))| (key, *copy, from, to)).collect()
            };
            assert_eq!(seen(refresh_spans(ranges.iter().copied())), seen(alone));
        }
    }

    /// The line's ranges, shared: joined and cleared as a list of them is,
    /// and a reader's clone keeps what it saw whatever follows.
    #[test]
    fn shared_ranges_are_joined_as_before_and_readers_keep_theirs() {
        let mut random = Random(3);
        let (mut shared, mut plain) = (Shared::NONE, Vec::new());
        let mut held: Vec<(Shared, Vec<(usize, usize)>)> = Vec::new();
        for _ in 0..5000 {
            match random.below(10) {
                0 => {
                    shared.clear();
                    plain.clear();
                }
                1..3 => held.push((shared.clone(), plain.clone())),
                3 => drop(held.pop()),
                _ => {
                    let more: Vec<(usize, usize)> = (0..random.at(6))
                        .map(|_| {
                            let from = random.at(1000);
                            (from, from + random.at(30))
                        })
                        .collect();
                    shared.join(more.iter().copied());
                    join_ranges(&mut plain, more);
                }
            }
            assert_eq!(&shared[..], &plain[..]);
            assert_eq!(shared.is_empty(), plain.is_empty());
            for (clone, was) in &held {
                assert_eq!(&clone[..], &was[..]);
            }
        }
    }

    /// The one walk over a submission's lists finds what the scan, the look
    /// for copies done on the card read elsewhere and the look for writes
    /// over in-place reads found each on its own (also lists with steps only
    /// one of them looks at).
    #[test]
    fn one_walk_over_the_lists_finds_what_each_look_found_alone() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let mut random = Random(13);
        // Both answers of each look, and of the scan.
        let mut seen = [[0usize; 2]; 3];
        for _ in 0..40 {
            let lists: Vec<HostList> = (0..1 + random.at(6)).map(|_| host.new_list().unwrap()).collect();
            for list in &lists {
                // A kind or two of step per list.
                let kinds = [random.below(5), random.below(5)];
                for _ in 0..random.at(40) {
                    let (at, other, len) = (random.at(4096), random.at(4096), random.at(256));
                    let (step, kind) = match kinds[random.at(2)] {
                        0 => (Step::Copy(at, other, len), STEP_COPY),
                        1 => (Step::Fill(0, at, len, random.below(2).eq(&0).then_some(FillTo::Slot(1, 2))), STEP_FILL),
                        2 => (Step::Host(Box::new(|| {}), (at, at + len * random.at(2))), STEP_HOST),
                        3 => (Step::Plane((at, len), Box::new(|| {})), STEP_PLANE),
                        _ if random.below(6) == 0 => (Step::Run(Box::new(|| {})), STEP_RUN),
                        _ => (Step::Host(Box::new(|| {}), (0, 0)), STEP_HOST),
                    };
                    list.deferred().copies.push(step);
                    list.note_step(kind);
                }
            }
            let runs: Vec<&HostList> = lists.iter().collect();
            for _ in 0..20 {
                let ranges = |random: &mut Random, n: u64| {
                    let mut out = Vec::new();
                    join_ranges(
                        &mut out,
                        (0..random.below(n)).map(|_| {
                            let from = random.at(4096);
                            (from, from + random.at(300))
                        }),
                    );
                    out
                };
                let written = ranges(&mut random, 4);
                let in_place_reads = ranges(&mut random, 3);
                let copies = Copies::new(
                    (0..random.at(4))
                        .map(|_| {
                            let from = random.at(4096);
                            (from, from + random.at(300), random.at(3))
                        })
                        .collect(),
                );
                for collect_writes in [false, true] {
                    let once = scan_runs(&written, &runs, true, collect_writes, &copies, &in_place_reads, false);
                    let alone = scan_runs(&written, &runs, true, collect_writes, &Copies::default(), &[], false);
                    assert_eq!(once.copied_read, copied_read(&copies, &runs));
                    assert_eq!(once.war_blocked, war_blocked(&in_place_reads, &runs));
                    assert!(!alone.copied_read && !alone.war_blocked);
                    assert_eq!(once.blocked, alone.blocked);
                    assert_eq!(once.placed_waits_yes, alone.placed_waits_yes);
                    assert_eq!(once.does, alone.does);
                    assert_eq!(once.steps, alone.steps);
                    assert_eq!(once.raw_writes, alone.raw_writes);
                    let fills = |s: &RunsScan| s.fill_tos.iter().map(|f| (f.0, f.1.is_some())).collect::<Vec<_>>();
                    assert_eq!(fills(&once), fills(&alone));
                    for (seen, found) in seen.iter_mut().zip([once.copied_read, once.war_blocked, once.blocked]) {
                        seen[usize::from(found)] += 1;
                    }
                }
            }
            for list in &lists {
                list.close();
            }
        }
        assert!(seen.iter().flatten().all(|&n| n > 20), "{seen:?}");
    }

    /// Not a test: what the plan and the look for copies read elsewhere cost
    /// before and now, for the frame-rate notes (`cargo test --release -p
    /// victory-gpu --lib planning_costs -- --ignored --nocapture`).
    #[test]
    #[ignore = "timings only"]
    fn planning_costs() {
        let mut random = Random(17);
        let time = |what: &str, f: &mut dyn FnMut()| {
            let start = std::time::Instant::now();
            for _ in 0..200 {
                f();
            }
            eprintln!("{what}: {:.1} us", start.elapsed().as_secs_f64() * 1e6 / 200.0);
        };
        for n in [300usize, 3000] {
            let mut does: Vec<Does> = (0..n).map(|i| fill(0x10_0000 + i * 0x100, 0x1e0, i % 3 != 0)).collect();
            for i in (1..does.len()).rev() {
                does.swap(i, random.at(i as u64 + 1));
            }
            time(&format!("plan, {n} fills, before"), &mut || {
                std::hint::black_box(plan_before(std::hint::black_box(&does), 2, true, &mut None).ok());
            });
            time(&format!("plan, {n} fills, now"), &mut || {
                std::hint::black_box(plan(std::hint::black_box(&does), 2, true, &mut None).ok());
            });
        }
        for c in [2usize, 16, 128] {
            let spans: Vec<(usize, usize, usize)> = (0..c)
                .map(|_| {
                    let from = random.at(1 << 24);
                    (from, from + 0x5000, 1 + random.at(4))
                })
                .collect();
            let copies = Copies::new(spans.clone());
            let refreshes: Vec<(usize, usize, usize)> =
                (0..2000).map(|_| (random.at(1 << 24), 0x400 + random.at(0x4000), 1 + random.at(4))).collect();
            time(&format!("2000 refreshes against {c} copies, each looked at"), &mut || {
                std::hint::black_box(
                    refreshes
                        .iter()
                        .filter(|&&(at, len, s)| spans.iter().any(|&(from, to, k)| from < at + len && at < to && k != s))
                        .count(),
                );
            });
            time(&format!("2000 refreshes against {c} copies, sorted"), &mut || {
                std::hint::black_box(refreshes.iter().filter(|&&(at, len, s)| copies.meets(at, at + len, |k| k != s)).count());
            });
        }
    }

    #[test]
    fn taken_steps_bitset_merges_duplicate_lists_and_high_indices() {
        let steps = build_taken_steps(
            [
                (0x3000usize, 0usize),
                (0x1000, 63),
                (0x1000, 64),
                (0x2000, 129),
                (0x1000, 1000), // duplicate list appearing again later in submission
            ]
            .into_iter(),
        );
        assert_eq!(steps.len(), 3);
        assert!(taken_steps_has(&steps, 0x1000, 63));
        assert!(taken_steps_has(&steps, 0x1000, 64));
        assert!(taken_steps_has(&steps, 0x1000, 1000));
        assert!(!taken_steps_has(&steps, 0x1000, 62));
        assert!(!taken_steps_has(&steps, 0x1000, 65));
        assert!(!taken_steps_has(&steps, 0x1000, 1001));
        assert!(taken_steps_has(&steps, 0x2000, 129));
        assert!(!taken_steps_has(&steps, 0x2000, 0));
        assert!(taken_steps_has(&steps, 0x3000, 0));
        assert!(!taken_steps_has(&steps, 0x4000, 0));
    }

    #[test]
    fn mapped_pages_caches_two_recent_pages_and_stops_on_unmapped() {
        let mut room = MappedPages::new();
        let mut probes = 0usize;
        // Sequential fills inside page 0x10 and crossing into page 0x11.
        assert!(room.all_mapped_with(0x10_000, 0x10_200, |_| {
            probes += 1;
            true
        }));
        assert_eq!(probes, 1);
        assert!(room.all_mapped_with(0x10_200, 0x10_800, |_| {
            probes += 1;
            true
        }));
        assert_eq!(probes, 1, "MRU cache hit must not re-probe");
        assert!(room.all_mapped_with(0x10_f00, 0x11_100, |_| {
            probes += 1;
            true
        }));
        assert_eq!(probes, 2, "only the newly crossed page 0x11 is probed");
        // Both page 0x10 and 0x11 stay in the 2-entry MRU cache.
        assert!(room.all_mapped_with(0x10_400, 0x10_600, |_| {
            probes += 1;
            true
        }));
        assert!(room.all_mapped_with(0x11_400, 0x11_600, |_| {
            probes += 1;
            true
        }));
        assert_eq!(probes, 2);
        // Unmapped page returns false and is NOT cached.
        assert!(!room.all_mapped_with(0x12_000, 0x12_100, |_| {
            probes += 1;
            false
        }));
        assert_eq!(probes, 3);
        assert!(room.all_mapped_with(0x12_000, 0x12_100, |_| {
            probes += 1;
            true
        }));
        assert_eq!(probes, 4);
    }

    #[test]
    fn writer_index_merges_intervals_and_trims_safe_window() {
        let idx = WriterIndex::new(vec![
            Writer { shadow: None, from: 200, to: 300, copy: false, fences: [3, 0] },
            Writer { shadow: None, from: 250, to: 400, copy: false, fences: [0, 7] },
            Writer { shadow: None, from: 800, to: 900, copy: false, fences: [5, 2] },
        ]);
        // Overlapping None writers merge into two sorted intervals: [200, 400) and [800, 900),
        // preserving the max fence value for each engine independently.
        assert_eq!(idx.intervals.len(), 2);
        assert_eq!((idx.intervals[0].from, idx.intervals[0].to), (200, 400));
        assert_eq!(idx.intervals[0].fences, [3, 7]);
        assert_eq!((idx.intervals[1].from, idx.intervals[1].to), (800, 900));
        assert_eq!(idx.intervals[1].fences, [5, 2]);
        assert_eq!(idx.prefix_max_to, vec![400, 900]);
        // Querying [500, 600) with a non-zero shadow_ptr inside [100, 1000) must trim
        // out the conflicting None intervals [200, 400) and [800, 900) -> [400, 800).
        assert_eq!(idx.safe_window((500, 600), (100, 1000), 0xdead, (0, 2000)), Some((400, 800, [0, 0])));
        // Overlapping a conflicting writer directly produces None.
        assert_eq!(idx.safe_window((350, 500), (100, 1000), 0xdead, (0, 2000)), None);
    }

    #[test]
    fn in_place_war_conflict_blocks_untaken_cpu_writes_only() {
        let in_place_reads = [(0x2000usize, 0x2400usize)];
        let does = [
            copy(0x2100, 0x5000, 64, false), // overlaps read on CPU
            copy(0x3000, 0x5000, 64, false), // disjoint
            fill(0x2100, 64, true),          // read-only: no WAR
            Does::Placed { dst: 0x2300, src: 0x6000, len: 64 },
        ];
        // When step 0 is left on CPU, WAR conflict is detected.
        assert!(has_war_conflict(&does[..3], &[(2, 0)], &in_place_reads).is_some());
        // When step 0 is taken onto the card, no CPU WAR conflict remains in `does[..3]`.
        assert!(has_war_conflict(&does[..3], &[(0, 0), (2, 0)], &in_place_reads).is_none());
        // Placed copy writing over an in-flight in-place read is caught too.
        assert!(has_war_conflict(&does, &[(0, 0), (2, 0)], &in_place_reads).is_some());
        // No in-place reads in flight: always clear.
        assert!(has_war_conflict(&does, &[], &[]).is_none());
    }

    /// Reads are all before writes, between two buffers and within one, and
    /// the buffers are usable in the lists that follow in the same call.
    #[test]
    fn the_card_copies_what_is_recorded() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let (a, a_data) = host.shared_buffer(1 << 16).unwrap();
        let (b, b_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: mappings of 64 KiB.
        let (a_bytes, b_bytes) =
            unsafe { (std::slice::from_raw_parts_mut(a_data, 1 << 16), std::slice::from_raw_parts_mut(b_data, 1 << 16)) };
        for (i, (x, y)) in a_bytes.iter_mut().zip(b_bytes.iter_mut()).enumerate() {
            (*x, *y) = (i as u8 ^ (i >> 8) as u8, 0xee);
        }
        let was = a_bytes.to_vec();
        let own = host.own_list(false).unwrap();
        let mut between_state = D3D12_RESOURCE_STATE_COMMON;
        // Within `a` (there and back), from `a` to `b`, and a read alone.
        record(
            true,
            false,
            host,
            &own.list,
            &own.between,
            &mut between_state,
            &[(&a, 33, 0, 100), (&a, 2000, 256, 100), (&a, 5001, 512, 7), (&a, 9, 1024, 4)],
            &[(&a, 2000, 0, 100), (&a, 33, 256, 100), (&b, 77, 512, 7)],
        );
        // A level behind it, of what it wrote.
        record(
            false,
            false,
            host,
            &own.list,
            &own.between,
            &mut between_state,
            &[(&b, 77, 2048, 7)],
            &[(&b, 1077, 2048, 7)],
        );
        own.list.close();
        // A list behind it that uses the buffers in other ways.
        let next = host.new_list().unwrap();
        let (out, out_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: an open list; live buffers.
        unsafe {
            next.list.CopyBufferRegion(&out, 0, &own.between, 1024, 4);
            next.list.CopyBufferRegion(&b, 4096, &a, 33, 100);
        }
        next.close();
        host.execute(&[&own.list, &next]);
        // With the debug layer (`VICTORY_D3D12_DEBUG=1`, diagnostics).
        assert_eq!(host.log_messages(), None);
        assert_eq!(a_bytes[2000..2100], was[33..133]);
        assert_eq!(a_bytes[33..133], was[2000..2100]);
        assert_eq!(b_bytes[77..84], was[5001..5008]);
        assert_eq!(b_bytes[1077..1084], was[5001..5008]);
        assert_eq!(b_bytes[4096..4196], was[2000..2100]);
        // SAFETY: a mapping of 64 KiB.
        assert_eq!(unsafe { std::slice::from_raw_parts(out_data, 4) }, &was[9..13]);
        assert!(b_bytes[..77].iter().all(|&x| x == 0xee));
        a_bytes[2000..2100].copy_from_slice(&was[2000..2100]);
        a_bytes[33..133].copy_from_slice(&was[33..133]);
        assert_eq!(a_bytes, &was[..]);
        // As the landing does: its next use records anew.
        POOL[0].lock().unwrap().push(own);
        let own = host.own_list(false).unwrap();
        own.list.close();
    }

    #[test]
    fn first_enhanced_barriers_are_spec_valid_and_skip_empty() {
        let copy_src = D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32;
        let copy_dst = D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32;
        let gfx_sync = (D3D12_BARRIER_SYNC_ALL_SHADING.0
            | D3D12_BARRIER_SYNC_VERTEX_SHADING.0
            | D3D12_BARRIER_SYNC_INDEX_INPUT.0) as u32;
        let gfx_access = (D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
            | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0) as u32;
        for is_compute in [false, true] {
            for has_reads in [false, true] {
                for has_writes in [false, true] {
                    for has_direct in [false, true] {
                        let (barriers, n) =
                            first_enhanced_barriers_for(has_reads, has_writes, has_direct, is_compute);
                        let expected = usize::from(has_reads) + usize::from(has_writes) + usize::from(has_direct);
                        assert_eq!(n, expected);
                        for b in &barriers[..n] {
                            let sb = b.SyncBefore.0 as u32;
                            let sa = b.SyncAfter.0 as u32;
                            let ab = b.AccessBefore.0 as u32;
                            let aa = b.AccessAfter.0 as u32;
                            // Never combine COPY_SOURCE | COPY_DEST in AccessAfter.
                            assert_ne!(aa & (copy_src | copy_dst), copy_src | copy_dst);
                            // Never pair ACCESS_COMMON (0) with non-SYNC_ALL.
                            assert_ne!(ab, 0);
                            assert_ne!(aa, 0);
                            assert!(sync_supports_access(sb, ab));
                            assert!(sync_supports_access(sa, aa));
                            if is_compute {
                                assert_eq!(sb & gfx_sync, 0, "compute SyncBefore leaked graphics bits");
                                assert_eq!(sa & gfx_sync, 0, "compute SyncAfter leaked graphics bits");
                                assert_eq!(ab & gfx_access, 0, "compute AccessBefore leaked graphics bits");
                                assert_eq!(aa & gfx_access, 0, "compute AccessAfter leaked graphics bits");
                            }
                        }
                    }
                }
            }
        }
        // Empty level-0 with no direct slots emits 0 barriers.
        assert_eq!(first_enhanced_barriers(false, false, false).1, 0);
    }

    #[test]
    fn card_steps_record_barriers_close_cleanly() {
        let Some(host) = host() else {
            return;
        };
        let _ = host.log_messages();
        let (buf, _) = host.shared_buffer(4096).unwrap();
        for (has_reads, has_writes, has_direct) in [
            (false, false, false),
            (false, false, true),
            (true, false, false),
            (true, false, true),
            (false, true, false),
            (true, true, true),
        ] {
            let own = host.own_list(false).unwrap();
            let mut state = D3D12_RESOURCE_STATE_COMMON;
            let reads: &[(&ID3D12Resource, u64, u64, u64)] = if has_reads { &[(&buf, 0, 0, 64)] } else { &[] };
            let writes: &[(&ID3D12Resource, u64, u64, u64)] = if has_writes { &[(&buf, 256, 0, 64)] } else { &[] };
            record(true, has_direct, host, &own.list, &own.between, &mut state, reads, writes);
            own.list.close();
            assert_eq!(
                host.log_messages(),
                None,
                "card_steps::record({has_reads}, {has_writes}, {has_direct}) triggered debug layer error"
            );
            POOL[0].lock().unwrap().push(own);
            // Also validate compute-list Enhanced global barriers close cleanly on a COMPUTE list.
            let (gb, n) = first_enhanced_barriers_for(has_reads, has_writes, has_direct, true);
            if n > 0 {
                // SAFETY: plain D3D12 compute list creation and barrier recording.
                unsafe {
                    let alloc: ID3D12CommandAllocator = host
                        .device
                        .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
                        .unwrap();
                    let list: ID3D12GraphicsCommandList = host
                        .device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &alloc, None)
                        .unwrap();
                    let list7 = list.cast::<ID3D12GraphicsCommandList7>().ok();
                    place::global_barriers(host, &list, list7.as_ref(), &gb[..n]);
                    assert!(list.Close().is_ok());
                }
                assert_eq!(
                    host.log_messages(),
                    None,
                    "compute first_enhanced_barriers({has_reads}, {has_writes}, {has_direct}) triggered debug layer error"
                );
            }
        }
    }

    /// The whole way, in a process of its own with the relay on:
    /// `VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 cargo test -p victory-gpu --lib
    /// card_steps -- --ignored --test-threads=1`. A flight's list writes
    /// part of what the next submission's copy reads, the title wrote the
    /// rest; the copy is done on the card behind the flight, and a second
    /// one reads what the first wrote. Title memory ends as on the CPU.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 and a process of its own"]
    fn a_copy_behind_a_flight_reads_what_the_flight_wrote() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const LEN: usize = 4 << 20;
        // Without it (`TEST_UNWATCHED=1`) the title's bytes cannot be put in
        // under a flight's writes: the flights that declared them are waited
        // for.
        let write_watch = if std::env::var_os("TEST_UNWATCHED").is_some() { 0 } else { 0x20_0000 };
        let Some(host) = host() else {
            return;
        };
        assert!(relay_exact() && stage() == 2, "set VICTORY_RELAY=2 VICTORY_CARD_STEPS=2");
        // Two title buffers: in the first a copy within it, from it into the
        // second, and back.
        let (title, start) = {
            // SAFETY: memory of our own, never freed.
            let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | write_watch, PAGE_READWRITE) }.cast::<u8>();
            assert!(!base.is_null());
            // SAFETY: `LEN` bytes just committed.
            (unsafe { std::slice::from_raw_parts_mut(base, LEN) }, base as usize)
        };
        const HALF: usize = LEN / 2;
        crate::shadow::register(0x1111, start as u64, HALF as u64);
        crate::shadow::register(0x2222, (start + HALF) as u64, HALF as u64);
        let first = crate::shadow::find(start as u64, 64).unwrap();
        let (slow_from, slow_to) = (host.uav_buffer(64 << 20).unwrap(), host.uav_buffer(64 << 20).unwrap());
        let before = DONE[1].load(Ordering::Relaxed);
        let mut lists = Vec::new();
        for round in 0..8usize {
            // The title writes; then a "shader" of a flight writes 300 bytes
            // of what the copy reads, behind some work.
            let seed = |i: usize| (i * 7 + round * 13 + i / 251) as u8;
            for (i, b) in title[4000..6000].iter_mut().enumerate() {
                *b = seed(i);
            }
            let (upload, data) = host.upload_buffer(4096).unwrap();
            for i in 0..300 {
                // SAFETY: inside the mapping.
                unsafe { data.add(i).write(0x80 | (round * 31 + i) as u8) };
            }
            let a = host.new_list().unwrap();
            first.refresh(&a, start as u64, HALF as u64);
            first.gpu_writes(&a, start as u64, HALF as u64);
            // SAFETY: an open list; live buffers.
            unsafe {
                for _ in 0..24 {
                    a.list.CopyBufferRegion(&slow_to, 0, &slow_from, 0, 64 << 20);
                }
                a.list.CopyBufferRegion(&first.buffer, 4500, &upload, 0, 300);
                a.list
                    .ResourceBarrier(&[transition(&first.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            }
            a.close();
            host.execute_own(&a);
            // With the flight in the air, beside what it writes.
            for (i, b) in title[5300..5400].iter_mut().enumerate() {
                *b = seed(1300 + i) ^ 0x5c;
            }
            // Thousands of runs of bytes of its own.
            for b in title[1_700_000..1_708_000].iter_mut().step_by(2) {
                *b = 1 + round as u8;
            }
            // Into the second buffer, and within the first.
            let b = host.new_list().unwrap();
            b.defer_copy((start + HALF + 100) as *mut u8, (start + 4001) as *const u8, 1500);
            b.defer_copy((start + 900_001) as *mut u8, (start + 4400) as *const u8, 777);
            b.defer_copy((start + HALF + 10_000) as *mut u8, (start + 1_700_000) as *const u8, 8000);
            // What depends on them: a copy of the first copy, upload memory
            // filled from that, and the first one's bytes copied over.
            b.defer_copy((start + 1_500_000) as *mut u8, (start + HALF + 600) as *const u8, 700);
            let (staging, staged) = b.upload(host, 4096).unwrap();
            b.defer_fill_buffer(&staging, staged, (start + 1_500_100) as *const u8, 500);
            b.defer_copy((start + HALF + 300) as *mut u8, (start + 8000) as *const u8, 64);
            b.close();
            host.execute_own(&b);
            // What the first wrote, read by the next submission.
            let c = host.new_list().unwrap();
            c.defer_copy((start + 1_200_000) as *mut u8, (start + HALF + 100) as *const u8, 1500);
            c.close();
            let number = host.execute_own(&c);
            settle_now(WHY_SYNC);
            assert!(FINISHED.load(Ordering::Acquire) >= number);
            let wanted: Vec<u8> = (0..2000)
                .map(|i| match i {
                    500..800 => 0x80 | (round * 31 + i - 500) as u8,
                    1300..1400 => seed(i) ^ 0x5c,
                    _ => seed(i),
                })
                .collect();
            assert!(title[4000..6000] == wanted[..], "what the flight wrote, round {round}");
            // (The copy over the first one's bytes came last.)
            let mut over = wanted[1..1501].to_vec();
            over[200..264].fill(0);
            assert!(title[HALF + 100..HALF + 1600] == over[..], "the copy to the other buffer, round {round}");
            assert!(title[1_500_000..1_500_700] == wanted[501..1201], "the copy behind a copy, round {round}");
            // SAFETY: the mapping, which the flight wrote and has landed.
            let staged = unsafe { std::slice::from_raw_parts(staged, 500) };
            assert!(staged == &wanted[601..1101], "the fill behind it, round {round}");
            assert!(title[900_001..900_778] == wanted[400..1177], "the copy within the buffer, round {round}");
            assert!(title[1_200_000..1_201_500] == over[..], "the copy of the copy, round {round}");
            assert!(title[HALF..HALF + 100].iter().all(|&x| x == 0));
            assert!(title[HALF + 1600..HALF + 10_000].iter().all(|&x| x == 0));
            assert!(title[HALF + 18_000..].iter().all(|&x| x == 0));
            let runs = &title[HALF + 10_000..HALF + 18_000];
            assert!(runs.chunks(2).all(|b| b == [1 + round as u8, 0]), "the runs, round {round}");
            a.keep(&upload);
            lists.extend([a, b, c]);
        }
        assert_eq!(host.log_messages(), None);
        let done = DONE[1].load(Ordering::Relaxed) - before;
        eprintln!("{done} of 48 copies were done on the card, {} submissions waited", DONE[3].load(Ordering::Relaxed));
        eprintln!("settles for title memory under shader writes: {}", LATE_STATS[WHY_STALE].load(Ordering::Relaxed));
        assert!(done >= 20, "only {done} copies were done on the card");
    }
}
