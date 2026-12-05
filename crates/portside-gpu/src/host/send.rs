//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`PORTSIDE_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `PORTSIDE_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`PORTSIDE_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("PORTSIDE_UNDER_WORDS").is_none_or(|v| v != "0"))
}

/// Maximum number of dirty shadow buffers coalesced into one `SCATTER_MULTI` dispatch.
const MULTI_SLOTS: usize = 8;

/// Maximum `(offset, word)` scatter pairs handled by one 1-D compute dispatch
/// (`64` threads/group * `65535` max thread groups per dimension).
const MAX_DISPATCH_WORDS: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

/// Coalesces up to 8 distinct dirty shadow buffers into a single compute dispatch.
///
/// Root signature uses 34 DWORDs (`16` root constants + `2` root SRV + `8 * 2` root UAVs,
/// well under the 64-DWORD D3D12 limit and requiring zero descriptor heap switches):
/// - `ends0` / `ends1`: cumulative pair counts `ends[0..8]` (`ends1.w == total_words`;
///   unused trailing slots repeat `total_words` so out-of-range threads exit early).
/// - `bias0` / `bias1`: per-slot byte-offset bias `((pairs_at[k] - min_at) - start_k * 8) mod 2^32`
///   so every buffer's pairs stay 64-byte write-combining aligned in `pairs` (`t0`) with full
///   32-bit byte offsets in every destination shadow buffer.
const SCATTER_MULTI: &str = r#"
#define RS "RootConstants(num32BitConstants=16, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), UAV(u7)"
cbuffer Batch : register(b0) {
    uint4 ends0;
    uint4 ends1;
    uint4 bias0;
    uint4 bias1;
};
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer dst0 : register(u0);
RWByteAddressBuffer dst1 : register(u1);
RWByteAddressBuffer dst2 : register(u2);
RWByteAddressBuffer dst3 : register(u3);
RWByteAddressBuffer dst4 : register(u4);
RWByteAddressBuffer dst5 : register(u5);
RWByteAddressBuffer dst6 : register(u6);
RWByteAddressBuffer dst7 : register(u7);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint tid = id.x;
    if (tid >= ends1.w) return;
    uint buf = (uint)(tid >= ends0.x)
             + (uint)(tid >= ends0.y)
             + (uint)(tid >= ends0.z)
             + (uint)(tid >= ends0.w)
             + (uint)(tid >= ends1.x)
             + (uint)(tid >= ends1.y)
             + (uint)(tid >= ends1.z);
    uint bias = (buf < 4u)
        ? ((buf < 2u) ? ((buf == 0u) ? bias0.x : bias0.y)
                      : ((buf == 2u) ? bias0.z : bias0.w))
        : ((buf < 6u) ? ((buf == 4u) ? bias1.x : bias1.y)
                      : ((buf == 6u) ? bias1.z : bias1.w));
    uint2 p = pairs.Load2(bias + tid * 8u);
    switch (buf) {
        case 0u: dst0.Store(p.x, p.y); break;
        case 1u: dst1.Store(p.x, p.y); break;
        case 2u: dst2.Store(p.x, p.y); break;
        case 3u: dst3.Store(p.x, p.y); break;
        case 4u: dst4.Store(p.x, p.y); break;
        case 5u: dst5.Store(p.x, p.y); break;
        case 6u: dst6.Store(p.x, p.y); break;
        default: dst7.Store(p.x, p.y); break;
    }
}
"#;

struct Pipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

struct Pass {
    single: Pipeline,
    multi: Option<Pipeline>,
}

fn build_pipeline(host: &Host, source: &str, label: &str) -> Option<Pipeline> {
    let code = compile(source, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
    // SAFETY: the code lives through the calls; the root signature is
    // inside it and `root` stays alive through `CreateComputePipelineState`.
    unsafe {
        let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
        let pso: ID3D12PipelineState = host
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
            .ok()?;
        name(&pso, || label.to_owned());
        Some(Pipeline { root, pso })
    }
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let single = build_pipeline(host, SCATTER, "portside: changed words sent to the card")?;
        let multi = build_pipeline(host, SCATTER_MULTI, "portside: changed words sent to the card (multi)");
        Some(Pass { single, multi })
    })
    .as_ref()
}

/// Whether the bytes a submission sends up are taken out of the CPU sides
/// by the kept threads while the submitting thread goes on with the
/// submission (`PORTSIDE_SEND_ASYNC`, read here once; on by default, `0`: the
/// submitting thread takes them with the helpers and waits, as before).
///
/// [`take`] lays out where every run goes in the submission's memory
/// first; the lists that copy from there need only that, not the bytes. So
/// the bytes are copied meanwhile, and the submitting thread records the
/// lists, plans the compare and so on, then helps with what is left and
/// waits ([`Memory::taken`]) before the first thing that may write a CPU side
/// again (`Host::submit`: the references of copies at their place in the
/// lists) and before the lists go to the card. The same bytes are taken: the
/// ranges are the dirty lists' at the moment they were taken
/// (`crate::shadow::card_dirty`), which nothing writes in between: the
/// refreshes of this submission are done and the next one's begin after it
/// is sent (the submission lock), and the landings leave them alone (they
/// are noted as sent with this submission's number, `SentRuns::near`). What
/// the card is given, and in what order, is the same.
///
/// The frame's first submission takes most of a frame's 15-20 MB (0.7 ms in
/// a timeline of the release build, where recording its list took 0.5).
fn async_take() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_SEND_ASYNC").is_none_or(|v| v != "0"))
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    /// With [`async_take`]: the copying of the bytes into it, not waited for
    /// yet. (First, so that a drop waits for it before the buffer goes.)
    taking: Option<crate::shadow::WideBegun>,
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

impl Memory {
    /// The bytes [`take`] put in are all there (with [`async_take`] it waits
    /// for them, helping with what is left; else nothing to do).
    pub(super) fn taken(&mut self) {
        if let Some(taking) = self.taking.take() {
            let began = std::time::Instant::now();
            let _waiting = crate::timeline::span("copies in the card's memory: taken, waited for");
            taking.finish();
            STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    if on_card() { 256 << 20 } else { 768 << 20 }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`PORTSIDE_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(8 << 20).next_power_of_two();
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        taking: None,
        buffer,
        data: data as usize,
        size,
    })
}

/// The submission has run.
pub(super) fn give_back(mut memory: Memory) {
    // (Waited for before the lists went to the card: nothing left.)
    memory.taken();
    let mut evicted = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(memory);
        spare.sort_by_key(|m| std::cmp::Reverse(m.size));
        let mut total: u64 = spare.iter().map(|m| m.size).sum();
        let limit = kept();
        let mut drop_count = 0usize;
        while total > limit && drop_count < spare.len() {
            total -= spare[drop_count].size;
            drop_count += 1;
        }
        if drop_count > 0 {
            evicted.extend(spare.drain(..drop_count));
        }
    }
    drop(evicted);
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides (the submitting thread's:
/// with [`async_take`] its laying out and starting, and its wait at
/// [`Memory::taken`]).
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
}

/// Word budget per parallel pair-packing job (~32 KiB WC output per job).
const WORDS_PER_JOB: usize = 4096;
/// Run-count cap per parallel pair-packing job (fans out sparse 1-word runs).
const RUNS_PER_JOB: usize = 512;
/// Maximum byte length of a single parallel `Move` chunk (256 KiB).
const MOVE_CHUNK: usize = 256 << 10;
/// Below this total output size, execute inline without waking `portside-wide`.
const INLINE_BYTES: u64 = 16 << 10;

/// One unit of work in [`take`]'s unified `portside-wide` dispatch.
enum SendJob {
    /// Pack `short_runs[run_start..run_end]` from `from` into `(offset, word)` pairs at `pair_off`.
    Pack {
        from: usize,
        run_start: usize,
        run_end: usize,
        pair_off: u64,
    },
    /// Bulk copy `len` bytes from `src` to `dst_off` inside the submission upload buffer.
    Move {
        src: usize,
        dst_off: u64,
        len: usize,
    },
}

/// 64-byte cache-line stack staging buffer (8 `(offset, word)` pairs) used to
/// coalesce short runs into full 64-byte write-combining bursts.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct PairLine([[u32; 2]; 8]);

/// Reusable per-thread staging vectors for [`take`] so submissions avoid
/// per-call heap allocations for `short_runs`, `jobs`, and `chunk_spans`.
#[derive(Default)]
struct TakeScratch {
    short_runs: Vec<(usize, usize)>,
    jobs: Vec<SendJob>,
    chunk_spans: Vec<(usize, usize, usize)>,
}

thread_local! {
    static TAKE_SCRATCH: std::cell::RefCell<TakeScratch> = const {
        std::cell::RefCell::new(TakeScratch {
            short_runs: Vec::new(),
            jobs: Vec::new(),
            chunk_spans: Vec::new(),
        })
    };
}

/// Flushes a full 64-byte staged cache line (8 pairs) to WC upload memory as two
/// back-to-back 32-byte AVX2 stores (non-temporal streaming when 32-byte aligned
/// so BAR/upload writes emit full 64-byte WC bursts without RFO cache pollution).
///
/// # Safety
/// AVX2 is available and `to` is valid for writing 8 `[u32; 2]` pairs (64 bytes).
/// If `aligned32` is `true`, `to` MUST be 32-byte aligned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn flush_line_avx2(line: &PairLine, to: *mut [u32; 2], aligned32: bool) {
    use std::arch::x86_64::*;
    // SAFETY: `line` is 64-byte aligned (64 bytes) and caller guarantees `to..+8` is valid
    // (and 32-byte aligned when `aligned32` is true).
    unsafe {
        let lp = line.0.as_ptr().cast::<__m256i>();
        let dp = to.cast::<__m256i>();
        let v0 = _mm256_load_si256(lp);
        let v1 = _mm256_load_si256(lp.add(1));
        if aligned32 {
            _mm256_stream_si256(dp, v0);
            _mm256_stream_si256(dp.add(1), v1);
        } else {
            _mm256_storeu_si256(dp, v0);
            _mm256_storeu_si256(dp.add(1), v1);
        }
    }
}

/// Packs `(offset, word)` scatter pairs for `ranges` into WC upload memory using
/// 64-byte cache-line stack staging so short 1–7 word runs coalesce into full
/// 64-byte AVX2 write-combining bursts, while >=8-word runs stream directly in
/// 64-byte bursts. Uses non-temporal `_mm256_stream_si256` when `to` is 32-byte
/// aligned (guaranteed by [`take`]'s 64-byte-aligned layout).
///
/// # Safety
/// AVX2 is available; for every `(a, b)` in `ranges`, `a <= b`, both are 4-byte
/// aligned, `[from + a .. from + b)` is readable, and `to` is valid for writing
/// `sum((b - a) / 4)` `[u32; 2]` pairs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_pairs_avx2(from: usize, ranges: &[(usize, usize)], mut to: *mut [u32; 2]) {
    use std::arch::x86_64::*;
    let aligned32 = (to as usize).is_multiple_of(32);
    let step16 = _mm_set1_epi32(16);
    let mut line = PairLine([[0, 0]; 8]);
    let mut count = 0usize;

    for &(a, b) in ranges {
        let mut offset = a;
        // Top off any partially filled 64-byte staging line first so a long run
        // can transition cleanly into the zero-copy 64-byte streaming path.
        if count != 0 {
            while count < 8 && offset < b {
                // SAFETY: caller guarantees `from + offset` is readable for 4 bytes.
                let word = unsafe { ((from + offset) as *const u32).read_unaligned() };
                line.0[count] = [offset as u32, word];
                count += 1;
                offset += 4;
            }
            if count == 8 {
                // SAFETY: `to..+8` is valid because 8 pairs were consumed from `ranges`;
                // advancing by 8 `[u32; 2]` (64 bytes) preserves 32-byte alignment.
                unsafe {
                    flush_line_avx2(&line, to, aligned32);
                    to = to.add(8);
                }
                count = 0;
            }
        }
        // Direct 64-byte WC streaming path: 8 source words (32 B) -> 8 pairs (64 B).
        if count == 0 && b - offset >= 32 {
            let mut offs = _mm_setr_epi32(
                offset as i32,
                (offset + 4) as i32,
                (offset + 8) as i32,
                (offset + 12) as i32,
            );
            while b - offset >= 32 {
                // SAFETY: `from + offset..+32` is readable and `to..+8` is writable
                // (and 32-byte aligned when `aligned32` is true).
                unsafe {
                    let w0 = _mm_loadu_si128((from + offset) as *const __m128i);
                    let w1 = _mm_loadu_si128((from + offset + 16) as *const __m128i);
                    let lo0 = _mm_unpacklo_epi32(offs, w0);
                    let hi0 = _mm_unpackhi_epi32(offs, w0);
                    let pair0 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo0), hi0, 1);
                    let offs1 = _mm_add_epi32(offs, step16);
                    let lo1 = _mm_unpacklo_epi32(offs1, w1);
                    let hi1 = _mm_unpackhi_epi32(offs1, w1);
                    let pair1 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo1), hi1, 1);
                    let dp = to.cast::<__m256i>();
                    if aligned32 {
                        _mm256_stream_si256(dp, pair0);
                        _mm256_stream_si256(dp.add(1), pair1);
                    } else {
                        _mm256_storeu_si256(dp, pair0);
                        _mm256_storeu_si256(dp.add(1), pair1);
                    }
                    to = to.add(8);
                    offs = _mm_add_epi32(offs1, step16);
                }
                offset += 32;
            }
        }
        // Stage a 4-word (16 B -> 32 B) tail into `line` with AVX2 when staging is empty.
        if count == 0 && b - offset >= 16 {
            let offs = _mm_setr_epi32(
                offset as i32,
                (offset + 4) as i32,
                (offset + 8) as i32,
                (offset + 12) as i32,
            );
            // SAFETY: `from + offset..+16` is readable; `line.0[0..4]` is 64-byte aligned.
            unsafe {
                let words = _mm_loadu_si128((from + offset) as *const __m128i);
                let lo = _mm_unpacklo_epi32(offs, words);
                let hi = _mm_unpackhi_epi32(offs, words);
                let pair = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                _mm256_store_si256(line.0.as_mut_ptr().cast::<__m256i>(), pair);
            }
            count = 4;
            offset += 16;
        }
        // Stage remaining 1..3 words into `line`, flushing whenever a full 64 B line fills.
        while offset < b {
            // SAFETY: caller guarantees `from + offset` is readable for 4 bytes.
            let word = unsafe { ((from + offset) as *const u32).read_unaligned() };
            line.0[count] = [offset as u32, word];
            count += 1;
            offset += 4;
            if count == 8 {
                // SAFETY: `to..+8` is valid because 8 pairs were consumed from `ranges`.
                unsafe {
                    flush_line_avx2(&line, to, aligned32);
                    to = to.add(8);
                }
                count = 0;
            }
        }
    }
    if count != 0 {
        // SAFETY: `to..+count` is valid for the remaining staged pairs.
        unsafe {
            std::ptr::copy_nonoverlapping(line.0.as_ptr(), to, count);
        }
    }
    if aligned32 {
        // Ensure all non-temporal WC stores are globally visible before GPU submission.
        _mm_sfence();
    }
}

/// Scalar fallback for [`pack_pairs_avx2`] with 64-byte stack staging to coalesce
/// short runs into 64-byte copies to WC upload memory.
///
/// # Safety
/// Same source/destination preconditions as [`pack_pairs_avx2`].
unsafe fn pack_pairs_scalar(from: usize, ranges: &[(usize, usize)], mut to: *mut [u32; 2]) {
    let mut line = PairLine([[0, 0]; 8]);
    let mut count = 0usize;
    for &(a, b) in ranges {
        let mut offset = a;
        while offset < b {
            // SAFETY: caller guarantees `from + offset` is readable for 4 bytes.
            let word = unsafe { ((from + offset) as *const u32).read_unaligned() };
            line.0[count] = [offset as u32, word];
            count += 1;
            offset += 4;
            if count == 8 {
                // SAFETY: caller guarantees `to..+8` is writable.
                unsafe {
                    std::ptr::copy_nonoverlapping(line.0.as_ptr(), to, 8);
                    to = to.add(8);
                }
                count = 0;
            }
        }
    }
    if count != 0 {
        // SAFETY: caller guarantees `to..+count` is writable.
        unsafe {
            std::ptr::copy_nonoverlapping(line.0.as_ptr(), to, count);
        }
    }
}

/// What [`lay_out`] found: per copy its sends, the bytes of the memory they
/// take, and the bytes moved, the runs moved and the words stored.
struct Layout {
    copies: Vec<Copy>,
    at: u64,
    moved_bytes: u64,
    moved_runs: u64,
    scatter_words: u64,
}

/// Lays out the sends of `dirty` (each copy's CPU side, where it is, and its
/// changed ranges, in order) in a submission's memory, and the work that
/// fills it into `scratch` (`jobs`, with `short_runs`): a single pass per
/// copy partitioning long runs (256 KiB `Move` chunks) and short
/// pair-scattered runs (word-budgeted `Pack` chunks) into ONE unified job
/// list, with 64-byte WC cache-line alignment for every run and pair stream.
fn lay_out<'a>(dirty: impl ExactSizeIterator<Item = (usize, &'a [(usize, usize)])>, scratch: &mut TakeScratch) -> Layout {
    let TakeScratch {
        short_runs,
        jobs,
        chunk_spans,
    } = scratch;
    short_runs.clear();
    jobs.clear();
    {
        let mut at = 0u64;
        let mut copies = Vec::with_capacity(dirty.len());
        let mut moved_bytes = 0u64;
        let mut moved_runs = 0u64;
        let mut total_scatter_words = 0u64;
        for (from, ranges) in dirty {
            let mut runs = Vec::new();
            let mut copy_words = 0usize;
            let short_start = short_runs.len();
            let mut chunk_start = short_start;
            let mut chunk_words = 0usize;
            chunk_spans.clear();
            for &(a, b) in ranges.iter() {
                let len = b - a;
                if short(a, len) {
                    short_runs.push((a, b));
                    let w = len / 4;
                    copy_words += w;
                    chunk_words += w;
                    let n_runs = short_runs.len() - chunk_start;
                    // Prefer splitting `Pack` chunks on 8-pair (64-byte) boundaries so
                    // adjacent parallel workers never share a WC cache line.
                    let over = chunk_words >= WORDS_PER_JOB || n_runs >= RUNS_PER_JOB;
                    let hard_cap = chunk_words >= WORDS_PER_JOB + 64 || n_runs >= RUNS_PER_JOB + 16;
                    if (over && chunk_words.is_multiple_of(8)) || hard_cap {
                        chunk_spans.push((chunk_start, short_runs.len(), chunk_words));
                        chunk_start = short_runs.len();
                        chunk_words = 0;
                    }
                } else {
                    runs.push((a, at, len));
                    moved_bytes += len as u64;
                    moved_runs += 1;
                    let mut off = 0usize;
                    while off < len {
                        let piece = (len - off).min(MOVE_CHUNK);
                        jobs.push(SendJob::Move {
                            src: from + a + off,
                            dst_off: at + off as u64,
                            len: piece,
                        });
                        off += piece;
                    }
                    at += (len as u64).next_multiple_of(64);
                }
            }
            if short_runs.len() > chunk_start {
                chunk_spans.push((chunk_start, short_runs.len(), chunk_words));
            }
            let pairs_at = at;
            copies.push(Copy {
                runs,
                pairs: (pairs_at, copy_words as u32),
            });
            total_scatter_words += copy_words as u64;
            at += (copy_words as u64 * 8).next_multiple_of(64);
            let mut pair_off = pairs_at;
            for &(run_start, run_end, words) in chunk_spans.iter() {
                jobs.push(SendJob::Pack {
                    from,
                    run_start,
                    run_end,
                    pair_off,
                });
                pair_off += words as u64 * 8;
            }
        }
        Layout {
            copies,
            at,
            moved_bytes,
            moved_runs,
            scatter_words: total_scatter_words,
        }
    }
}

/// Does one of [`lay_out`]'s jobs into memory mapped at `dst_base`.
///
/// # Safety
/// `job` and `short_runs` are of one [`lay_out`]; the copies' CPU sides it
/// reads are live, and `dst_base` maps at least the layout's bytes. Jobs of
/// one layout write apart from one another.
unsafe fn run_job(job: &SendJob, short_runs: &[(usize, usize)], dst_base: usize, has_avx2: bool) {
    match *job {
        SendJob::Pack {
            from,
            run_start,
            run_end,
            pair_off,
        } => {
            let to = (dst_base + pair_off as usize) as *mut [u32; 2];
            let ranges = &short_runs[run_start..run_end];
            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                // SAFETY: AVX2 verified; source & destination are valid and disjoint per job.
                unsafe { pack_pairs_avx2(from, ranges, to) };
                return;
            }
            let _ = has_avx2;
            // SAFETY: source & destination are valid and disjoint per job.
            unsafe { pack_pairs_scalar(from, ranges, to) };
        }
        SendJob::Move { src, dst_off, len } => {
            // SAFETY: source lies inside the shadow's CPU staging mapping and destination
            // lies inside `memory`, strictly disjoint across all jobs.
            unsafe {
                std::ptr::copy_nonoverlapping(src as *const u8, (dst_base + dst_off as usize) as *mut u8, len);
            }
        }
    }
}

/// How [`fill`] fills the memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fill {
    /// On this thread.
    Here,
    /// On the kept threads and this one, waited for.
    Wide,
    /// On the kept threads, not waited for ([`async_take`]).
    Begun,
}

/// How a layout of `jobs` jobs and `bytes` bytes is filled.
fn fill_of(jobs: usize, bytes: u64, begin: bool) -> Fill {
    if jobs <= 1 || bytes < INLINE_BYTES {
        Fill::Here
    } else if begin {
        Fill::Begun
    } else {
        Fill::Wide
    }
}

/// Fills memory mapped at `dst_base` with what `scratch` was laid out with
/// ([`lay_out`], `bytes` bytes); with [`Fill::Begun`] what is to be waited
/// for before the bytes are read or the copies' CPU sides written again.
///
/// # Safety
/// As [`run_job`], until the work returned is done.
unsafe fn fill(scratch: &mut TakeScratch, dst_base: usize, bytes: u64, begin: bool) -> Option<crate::shadow::WideBegun> {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    match fill_of(scratch.jobs.len(), bytes, begin) {
        Fill::Here => {
            for job in &scratch.jobs {
                // SAFETY: the caller's.
                unsafe { run_job(job, &scratch.short_runs, dst_base, has_avx2) };
            }
            None
        }
        Fill::Wide => {
            let (jobs, short_runs) = (&scratch.jobs, &scratch.short_runs);
            // SAFETY: the caller's.
            crate::shadow::wide_each_ref(jobs.len(), &|i| unsafe { run_job(&jobs[i], short_runs, dst_base, has_avx2) });
            None
        }
        Fill::Begun => {
            // The work owns its jobs (fresh ones of the same room stay for
            // the next layout).
            let (jobs_room, short_room) = (scratch.jobs.capacity(), scratch.short_runs.capacity());
            let jobs = std::mem::replace(&mut scratch.jobs, Vec::with_capacity(jobs_room));
            let short_runs = std::mem::replace(&mut scratch.short_runs, Vec::with_capacity(short_room));
            let n = jobs.len();
            Some(crate::shadow::wide_begin(
                n,
                // SAFETY: the caller's.
                Box::new(move |i| unsafe { run_job(&jobs[i], &short_runs, dst_base, has_avx2) }),
            ))
        }
    }
}

/// Takes what `dirty` sends up out of the CPU sides: with [`async_take`]
/// begun, and waited for at [`Memory::taken`].
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, std::sync::Arc<[(usize, usize)]>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    TAKE_SCRATCH.with_borrow_mut(|scratch| {
        let layout = lay_out(dirty.iter().map(|(shadow, ranges)| (shadow.card_data() as usize, &ranges[..])), scratch);
        if layout.at == 0 {
            return None;
        }
        let mut memory = memory(host, layout.at)?;
        // SAFETY: the copies of `dirty` are kept alive by the caller until
        // the memory is waited for (`CardPlan`: the memory goes first), and
        // `memory` maps `layout.at` bytes.
        memory.taking = unsafe { fill(scratch, memory.data, layout.at, async_take()) };
        STATS[0].fetch_add(layout.moved_bytes, Ordering::Relaxed);
        STATS[1].fetch_add(layout.moved_runs, Ordering::Relaxed);
        STATS[2].fetch_add(layout.scatter_words, Ordering::Relaxed);
        STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(Own {
            memory,
            copies: layout.copies,
        })
    })
}

/// One dirty shadow buffer's scatter input for chunk partitioning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScatterEntry {
    /// Index into `dirty` / `self.copies` (used for targeted UAV barriers if a
    /// duplicate shadow buffer ever spans chunks).
    dirty_idx: usize,
    /// Destination shadow buffer GPU virtual address (also serves as unique buffer
    /// identity so no two active UAV slots in a `SCATTER_MULTI` chunk alias).
    gpu_va: u64,
    /// 64-byte-aligned byte offset of this buffer's `(offset, word)` pairs inside
    /// `Own::memory.buffer`.
    pairs_at: u64,
    /// Number of `(offset, word)` pairs to scatter (`> 0`).
    words: u32,
}

/// One coalesced dispatch unit produced by [`partition_scatter_chunks`].
#[derive(Clone, Debug, PartialEq, Eq)]
enum ScatterChunk {
    /// Single-buffer dispatch using `SCATTER` (used for 1-buffer submits,
    /// 1-buffer trailing/split chunks, and any buffer exceeding `MAX_DISPATCH_WORDS`).
    Single {
        entry: ScatterEntry,
        /// `true` if `entry.gpu_va` was written by an earlier chunk and requires a
        /// UAV barrier before this dispatch.
        uav_barrier_before: bool,
    },
    /// Multi-buffer dispatch coalescing `2..=8` distinct shadow buffers into one
    /// `SCATTER_MULTI` dispatch.
    Multi {
        /// Number of active shadow buffers (`2..=MULTI_SLOTS`).
        count: usize,
        /// GPU VAs bound to `u0..u7`; unused trailing slots `count..8` repeat the
        /// last active buffer's GPU VA (`uavs[count - 1]`) so every root UAV
        /// descriptor is a valid non-null GPU VA.
        uavs: [u64; MULTI_SLOTS],
        /// `dirty` indices for active slots `0..count` (unused trailing slots are `0`).
        dirty_indices: [usize; MULTI_SLOTS],
        /// Bitmask of active slots (`0..count`) whose `gpu_va` appeared in an
        /// earlier chunk and therefore need a UAV barrier before this dispatch.
        uav_barrier_mask: u8,
        /// Minimum `pairs_at` among active slots (64-byte aligned); `t0` is bound
        /// to `memory_va + min_at`.
        min_at: u64,
        /// Cumulative pair counts `ends[0..8]` passed as `ends0`/`ends1`.
        /// Unused trailing slots `count..8` hold `total_words` (`ends[7]`).
        ends: [u32; MULTI_SLOTS],
        /// Per-slot byte-offset biases `biases[0..8]` passed as `bias0`/`bias1`,
        /// where `biases[k] = ((pairs_at[k] - min_at) as u32).wrapping_sub(start_k * 8)`.
        biases: [u32; MULTI_SLOTS],
        /// Total pair count across all active slots (`== ends[7]`, `<= max_words`).
        total_words: u32,
    },
}

struct ScatterChunker {
    chunks: Vec<ScatterChunk>,
    prior_vas: Vec<u64>,
    pending: [ScatterEntry; MULTI_SLOTS],
    pending_len: usize,
    pending_words: u32,
    pending_min_at: u64,
    pending_max_end: u64,
}

impl ScatterChunker {
    fn new(cap_hint: usize) -> Self {
        const EMPTY: ScatterEntry = ScatterEntry {
            dirty_idx: 0,
            gpu_va: 0,
            pairs_at: 0,
            words: 0,
        };
        Self {
            chunks: Vec::with_capacity(cap_hint),
            prior_vas: Vec::new(),
            pending: [EMPTY; MULTI_SLOTS],
            pending_len: 0,
            pending_words: 0,
            pending_min_at: u64::MAX,
            pending_max_end: 0,
        }
    }

    fn flush(&mut self, record_prior: bool) {
        let count = self.pending_len;
        if count == 0 {
            return;
        }
        if count == 1 {
            let entry = self.pending[0];
            let uav_barrier_before = self.prior_vas.contains(&entry.gpu_va);
            if record_prior && !uav_barrier_before {
                self.prior_vas.push(entry.gpu_va);
            }
            self.chunks.push(ScatterChunk::Single {
                entry,
                uav_barrier_before,
            });
        } else {
            let min_at = self.pending_min_at;
            let last_va = self.pending[count - 1].gpu_va;
            let mut uavs = [last_va; MULTI_SLOTS];
            let mut dirty_indices = [0usize; MULTI_SLOTS];
            let mut ends = [0u32; MULTI_SLOTS];
            let mut biases = [0u32; MULTI_SLOTS];
            let mut uav_barrier_mask = 0u8;
            let mut cum = 0u32;
            for (k, &e) in self.pending[..count].iter().enumerate() {
                uavs[k] = e.gpu_va;
                dirty_indices[k] = e.dirty_idx;
                let rel_at = (e.pairs_at - min_at) as u32;
                biases[k] = rel_at.wrapping_sub(cum.wrapping_mul(8));
                cum += e.words;
                ends[k] = cum;
                if self.prior_vas.contains(&e.gpu_va) {
                    uav_barrier_mask |= 1u8 << k;
                }
            }
            ends[count..].fill(cum);
            if record_prior {
                for (k, &e) in self.pending[..count].iter().enumerate() {
                    if (uav_barrier_mask & (1u8 << k)) == 0 {
                        self.prior_vas.push(e.gpu_va);
                    }
                }
            }
            self.chunks.push(ScatterChunk::Multi {
                count,
                uavs,
                dirty_indices,
                uav_barrier_mask,
                min_at,
                ends,
                biases,
                total_words: cum,
            });
        }
        self.pending_len = 0;
        self.pending_words = 0;
        self.pending_min_at = u64::MAX;
        self.pending_max_end = 0;
    }
}

/// Partitions active scatter entries into `Single` (`SCATTER`) and `Multi`
/// (`SCATTER_MULTI`, up to 8 distinct buffers per dispatch) chunks.
///
/// Safety invariants upheld for every emitted chunk:
/// - No two active slots in a `Multi` chunk share a `gpu_va` (no UAV aliasing).
/// - Every `Multi` chunk has `2..=MULTI_SLOTS` active buffers, `total_words <= max_words`,
///   and relative byte span `<= u32::MAX` (so 32-bit `Load2` addressing never overflows).
/// - Any buffer re-written in a later chunk is flagged for a targeted UAV barrier.
fn partition_scatter_chunks(entries: &[ScatterEntry], max_words: u32) -> Vec<ScatterChunk> {
    let mut chunker = ScatterChunker::new(entries.len().div_ceil(MULTI_SLOTS));
    for &entry in entries {
        if entry.words == 0 {
            continue;
        }
        let byte_len = u64::from(entry.words) * 8;
        // A single buffer exceeding `max_words` or the 32-bit raw-SRV byte span
        // runs through `SCATTER`'s sliced dispatch loop.
        if entry.words > max_words || byte_len > u64::from(u32::MAX) {
            chunker.flush(true);
            let uav_barrier_before = chunker.prior_vas.contains(&entry.gpu_va);
            if !uav_barrier_before {
                chunker.prior_vas.push(entry.gpu_va);
            }
            chunker.chunks.push(ScatterChunk::Single {
                entry,
                uav_barrier_before,
            });
            continue;
        }
        let entry_end = entry.pairs_at.saturating_add(byte_len);
        if chunker.pending_len > 0 {
            let full = chunker.pending_len >= MULTI_SLOTS;
            let dup = chunker.pending[..chunker.pending_len]
                .iter()
                .any(|p| p.gpu_va == entry.gpu_va);
            let over_words = chunker
                .pending_words
                .checked_add(entry.words)
                .is_none_or(|sum| sum > max_words);
            let new_min = chunker.pending_min_at.min(entry.pairs_at);
            let new_max = chunker.pending_max_end.max(entry_end);
            let over_span = new_max - new_min > u64::from(u32::MAX);
            if full || dup || over_words || over_span {
                chunker.flush(true);
            }
        }
        chunker.pending[chunker.pending_len] = entry;
        chunker.pending_len += 1;
        chunker.pending_words += entry.words;
        chunker.pending_min_at = chunker.pending_min_at.min(entry.pairs_at);
        chunker.pending_max_end = chunker.pending_max_end.max(entry_end);
    }
    chunker.flush(false);
    chunker.chunks
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoundPass {
    None,
    Single,
    Multi,
}

/// Dispatches the single-buffer `SCATTER` shader for `entry`, slicing into
/// `MAX_DISPATCH_WORDS` batches when a single buffer exceeds the 1-D group limit.
///
/// # Safety
/// `list` is an open compute-capable command list with `Pass::single` bound;
/// `memory_va` and `entry.gpu_va` are live GPU virtual addresses and
/// `[entry.pairs_at .. entry.pairs_at + entry.words * 8)` lies in `Own::memory`.
unsafe fn record_single(list: &ID3D12GraphicsCommandList, memory_va: u64, entry: ScatterEntry) {
    // SAFETY: caller guarantees `Pass::single` is bound and all GPU VAs are live and in-bounds.
    unsafe {
        list.SetComputeRootUnorderedAccessView(2, entry.gpu_va);
        let mut done = 0u32;
        while done < entry.words {
            let n = (entry.words - done).min(MAX_DISPATCH_WORDS);
            // Both `entry.pairs_at` (64 B aligned) and `done * 8` (multiple of 512 B)
            // preserve 64-byte alignment and keep the 32-bit `Load2` offset in bounds.
            list.SetComputeRootShaderResourceView(1, memory_va + entry.pairs_at + u64::from(done) * 8);
            let constants = [0u32, n];
            list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
            list.Dispatch(n.div_ceil(64), 1, 1);
            done += n;
        }
    }
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Copies stay in their final
    /// upload state (`COPY_DEST`, `UNORDERED_ACCESS`, or `None` if untouched)
    /// so the caller batches every `-> NON_PIXEL_SHADER_RESOURCE` transition for
    /// hashed copies into its single `pre_barriers` call alongside non-dirty
    /// hash transitions and `before` UAV barriers, and transitions unhashed
    /// copies once directly back to `COMMON` before the submission's lists run
    /// in the same `ExecuteCommandLists` call.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, std::sync::Arc<[(usize, usize)]>)],
        looked: impl Fn(&Shadow) -> bool,
        _hashed: impl Fn(&Shadow) -> bool,
    ) -> Vec<Option<D3D12_RESOURCE_STATES>> {
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let mut first = Vec::new();
        let mut states = Vec::with_capacity(dirty.len());
        let mut scatter_entries = Vec::new();
        for (idx, ((shadow, _), copy)) in dirty.iter().zip(&self.copies).enumerate() {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, &self.memory.buffer, from, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                // SAFETY: `shadow.buffer` is live for the duration of `record`.
                let gpu_va = unsafe { shadow.buffer.GetGPUVirtualAddress() };
                scatter_entries.push(ScatterEntry {
                    dirty_idx: idx,
                    gpu_va,
                    pairs_at: copy.pairs.0,
                    words: copy.pairs.1,
                });
                state = Some(write);
            }
            states.push(state);
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if !scatter_entries.is_empty() && let Some(pass) = pass(host) {
                let memory_va = self.memory.buffer.GetGPUVirtualAddress();
                if let Some(multi) = pass.multi.as_ref()
                    && scatter_entries.len() >= 2
                {
                    let chunks = partition_scatter_chunks(&scatter_entries, MAX_DISPATCH_WORDS);
                    let mut bound = BoundPass::None;
                    let mut uav_barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
                    for chunk in chunks {
                        match chunk {
                            ScatterChunk::Single {
                                entry,
                                uav_barrier_before,
                            } => {
                                if uav_barrier_before {
                                    list.ResourceBarrier(&[uav_barrier(Some(&dirty[entry.dirty_idx].0.buffer))]);
                                }
                                if bound != BoundPass::Single {
                                    list.SetComputeRootSignature(&pass.single.root);
                                    list.SetPipelineState(&pass.single.pso);
                                    bound = BoundPass::Single;
                                }
                                record_single(list, memory_va, entry);
                            }
                            ScatterChunk::Multi {
                                count,
                                uavs,
                                dirty_indices,
                                uav_barrier_mask,
                                min_at,
                                ends,
                                biases,
                                total_words,
                            } => {
                                if uav_barrier_mask != 0 {
                                    uav_barriers.clear();
                                    for (slot, &dirty_idx) in dirty_indices[..count].iter().enumerate() {
                                        if (uav_barrier_mask & (1u8 << slot)) != 0 {
                                            uav_barriers.push(uav_barrier(Some(&dirty[dirty_idx].0.buffer)));
                                        }
                                    }
                                    if !uav_barriers.is_empty() {
                                        list.ResourceBarrier(&uav_barriers);
                                    }
                                }
                                if bound != BoundPass::Multi {
                                    list.SetComputeRootSignature(&multi.root);
                                    list.SetPipelineState(&multi.pso);
                                    bound = BoundPass::Multi;
                                }
                                let mut constants = [0u32; 16];
                                constants[..8].copy_from_slice(&ends);
                                constants[8..].copy_from_slice(&biases);
                                list.SetComputeRoot32BitConstants(0, 16, constants.as_ptr().cast(), 0);
                                list.SetComputeRootShaderResourceView(1, memory_va + min_at);
                                for (slot, &uav_va) in uavs.iter().enumerate() {
                                    list.SetComputeRootUnorderedAccessView(2 + slot as u32, uav_va);
                                }
                                list.Dispatch(total_words.div_ceil(64), 1, 1);
                            }
                        }
                    }
                } else {
                    // 1-buffer fast path (zero chunking overhead) or fallback if `SCATTER_MULTI` unavailable.
                    list.SetComputeRootSignature(&pass.single.root);
                    list.SetPipelineState(&pass.single.pso);
                    for (i, &entry) in scatter_entries.iter().enumerate() {
                        if i > 0 && scatter_entries[..i].iter().any(|p| p.gpu_va == entry.gpu_va) {
                            list.ResourceBarrier(&[uav_barrier(Some(&dirty[entry.dirty_idx].0.buffer))]);
                        }
                        record_single(list, memory_va, entry);
                    }
                }
            }
        }
        states
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    #[cfg(target_arch = "x86_64")]
    use super::pack_pairs_avx2;
    use super::{
        MAX_DISPATCH_WORDS, MULTI_SLOTS, SCATTER, SCATTER_MULTI, ScatterChunk, ScatterEntry,
        pack_pairs_scalar, partition_scatter_chunks,
    };

    fn reference_pairs(src: &[u8], ranges: &[(usize, usize)]) -> Vec<[u32; 2]> {
        let mut out = Vec::new();
        for &(a, b) in ranges {
            for off in (a..b).step_by(4) {
                let word = u32::from_le_bytes(src[off..off + 4].try_into().unwrap());
                out.push([off as u32, word]);
            }
        }
        out
    }

    #[test]
    fn pack_pairs_staged_avx2_and_scalar_match_reference() {
        const CANARY: [u32; 2] = [0xDEAD_BEEF, 0xCAFE_BABE];
        let mut src = vec![0u8; 4096];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131)) ^ (i >> 3)) as u8;
        }
        let mut cases: Vec<Vec<(usize, usize)>> = vec![
            vec![],
            vec![(0, 4)],
            vec![(4, 16)],
            vec![(8, 24)],
            vec![(0, 28)],
            vec![(0, 32)],
            vec![(0, 36)],
            vec![(0, 64)],
            vec![(12, 76)],
            // Mixed lengths wrapping across 8-pair (64 B) staging boundaries mid-run.
            vec![
                (0, 4),
                (16, 56),
                (64, 76),
                (80, 100),
                (128, 160),
                (164, 172),
                (200, 248),
                (256, 260),
                (264, 520),
            ],
        ];
        // Add 40 deterministic randomized short-run mixes (1..=64 words per run).
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        for _ in 0..40 {
            let count = 1 + (next() % 24);
            let mut ranges = Vec::with_capacity(count);
            for _ in 0..count {
                let words = 1 + (next() % 64);
                let len = words * 4;
                let a = (next() % ((src.len() - len) / 4 + 1)) * 4;
                ranges.push((a, a + len));
            }
            cases.push(ranges);
        }

        for (case_idx, ranges) in cases.iter().enumerate() {
            let expected = reference_pairs(&src, ranges);
            let n = expected.len();

            let mut scalar_buf = vec![CANARY; n + 2];
            // SAFETY: `src` covers all `ranges`, `scalar_buf[1..1 + n]` has length `n`.
            unsafe {
                pack_pairs_scalar(src.as_ptr() as usize, ranges, scalar_buf.as_mut_ptr().add(1));
            }
            assert_eq!(scalar_buf[0], CANARY, "scalar leading canary clobbered (case {case_idx})");
            assert_eq!(scalar_buf[n + 1], CANARY, "scalar trailing canary clobbered (case {case_idx})");
            assert_eq!(&scalar_buf[1..1 + n], expected.as_slice(), "scalar mismatch (case {case_idx})");

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut avx2_buf = vec![CANARY; n + 2];
                // SAFETY: AVX2 detected, `src` covers `ranges`, `avx2_buf[1..1 + n]` has length `n`.
                unsafe {
                    pack_pairs_avx2(src.as_ptr() as usize, ranges, avx2_buf.as_mut_ptr().add(1));
                }
                assert_eq!(avx2_buf[0], CANARY, "avx2 leading canary clobbered (case {case_idx})");
                assert_eq!(avx2_buf[n + 1], CANARY, "avx2 trailing canary clobbered (case {case_idx})");
                assert_eq!(&avx2_buf[1..1 + n], expected.as_slice(), "avx2 mismatch (case {case_idx})");

                // Also verify the 64-byte-aligned non-temporal streaming (`_mm256_stream_si256`) path.
                let lines = (n + 16).div_ceil(8);
                let mut aligned_lines = vec![super::PairLine([CANARY; 8]); lines];
                let aligned_ptr = aligned_lines.as_mut_ptr().cast::<[u32; 2]>();
                assert_eq!((aligned_ptr as usize) % 64, 0);
                // SAFETY: AVX2 detected, `aligned_ptr` is 64-byte aligned with `lines * 8 >= n + 16` slots.
                unsafe {
                    pack_pairs_avx2(src.as_ptr() as usize, ranges, aligned_ptr.add(8));
                }
                // SAFETY: same backing slice of `lines * 8` `[u32; 2]` pairs.
                let flat = unsafe { std::slice::from_raw_parts(aligned_ptr, lines * 8) };
                assert_eq!(&flat[..8], &[CANARY; 8], "avx2 aligned leading canary clobbered (case {case_idx})");
                assert_eq!(&flat[8..8 + n], expected.as_slice(), "avx2 aligned mismatch (case {case_idx})");
                assert_eq!(flat[8 + n], CANARY, "avx2 aligned trailing canary clobbered (case {case_idx})");
            }
        }
    }

    fn make_entry(dirty_idx: usize, gpu_va: u64, pairs_at: u64, words: u32) -> ScatterEntry {
        ScatterEntry {
            dirty_idx,
            gpu_va,
            pairs_at,
            words,
        }
    }

    /// Simulates the exact `SCATTER` / `SCATTER_MULTI` HLSL addressing and dispatch
    /// math on CPU so tests verify both chunk metadata and end-to-end scattered values.
    fn simulate_chunks(chunks: &[ScatterChunk], upload: &[u8], dsts: &mut HashMap<u64, Vec<u32>>) {
        for chunk in chunks {
            match chunk {
                ScatterChunk::Single { entry, .. } => {
                    let dst = dsts.get_mut(&entry.gpu_va).expect("missing destination buffer");
                    for i in 0..entry.words {
                        let at = (entry.pairs_at + u64::from(i) * 8) as usize;
                        let off = u32::from_le_bytes(upload[at..at + 4].try_into().unwrap());
                        let val = u32::from_le_bytes(upload[at + 4..at + 8].try_into().unwrap());
                        dst[(off / 4) as usize] = val;
                    }
                }
                ScatterChunk::Multi {
                    count,
                    uavs,
                    min_at,
                    ends,
                    biases,
                    total_words,
                    ..
                } => {
                    assert!((2..=MULTI_SLOTS).contains(count));
                    assert_eq!(ends[MULTI_SLOTS - 1], *total_words);
                    assert!(ends[*count..].iter().all(|&e| e == *total_words));
                    let last_va = uavs[*count - 1];
                    assert_ne!(last_va, 0);
                    assert!(uavs[*count..].iter().all(|&va| va == last_va));
                    for (i, &va) in uavs[..*count].iter().enumerate() {
                        assert!(
                            !uavs[i + 1..*count].contains(&va),
                            "duplicate UAV in same SCATTER_MULTI chunk"
                        );
                    }
                    let threads = total_words.div_ceil(64) * 64;
                    for tid in 0..threads {
                        if tid >= ends[7] {
                            continue;
                        }
                        let buf = usize::from(tid >= ends[0])
                            + usize::from(tid >= ends[1])
                            + usize::from(tid >= ends[2])
                            + usize::from(tid >= ends[3])
                            + usize::from(tid >= ends[4])
                            + usize::from(tid >= ends[5])
                            + usize::from(tid >= ends[6]);
                        assert!(buf < *count, "thread {tid} indexed inactive UAV slot {buf}");
                        let bias = if buf < 4 {
                            if buf < 2 {
                                if buf == 0 { biases[0] } else { biases[1] }
                            } else if buf == 2 {
                                biases[2]
                            } else {
                                biases[3]
                            }
                        } else if buf < 6 {
                            if buf == 4 { biases[4] } else { biases[5] }
                        } else if buf == 6 {
                            biases[6]
                        } else {
                            biases[7]
                        };
                        assert_eq!(bias, biases[buf]);
                        let rel = bias.wrapping_add(tid.wrapping_mul(8));
                        let at = (*min_at + u64::from(rel)) as usize;
                        let off = u32::from_le_bytes(upload[at..at + 4].try_into().unwrap());
                        let val = u32::from_le_bytes(upload[at + 4..at + 8].try_into().unwrap());
                        let dst = dsts.get_mut(&uavs[buf]).expect("missing destination buffer");
                        dst[(off / 4) as usize] = val;
                    }
                }
            }
        }
    }

    /// What [`super::lay_out`] lays out, filled on this thread, on the kept
    /// threads waited for, and begun on them and waited for later
    /// (`PORTSIDE_SEND_ASYNC`): the same bytes every way, and each copy's runs
    /// and pairs hold its CPU side's bytes at its ranges.
    #[test]
    fn taking_begun_puts_the_same_bytes_as_taking_waited_for() {
        use super::{Fill, Layout, TakeScratch, fill, fill_of, lay_out, run_job};
        // Three CPU sides, one of them with a run longer than a `Move` chunk.
        let sizes = [3usize << 20, 64 << 10, 700 << 10];
        let sides: Vec<Vec<u8>> = sizes
            .iter()
            .enumerate()
            .map(|(k, &n)| (0..n).map(|i| (i.wrapping_mul(2654435761) >> (k + 3)) as u8 ^ (i >> 11) as u8).collect())
            .collect();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        // Per side its ranges in order, apart: short aligned ones (pairs),
        // short unaligned and long ones (moves), one of 2.5 MiB.
        let mut ranges: Vec<Vec<(usize, usize)>> = Vec::new();
        for (k, &n) in sizes.iter().enumerate() {
            let mut rs = Vec::new();
            let mut at = 0usize;
            if k == 0 {
                rs.push((4096, 4096 + (5 << 19)));
                at = 4096 + (5 << 19) + 64;
            }
            while at + 9000 < n {
                let len = match next() % 4 {
                    0 => 4 * (1 + next() % 64),
                    1 => 1 + next() % 255,
                    2 => 4 * (65 + next() % 2000),
                    _ => 4 * (1 + next() % 8),
                };
                let a = at + (next() % 64) * 4 + (next() % 2) * (next() % 4);
                rs.push((a, a + len));
                at = a + len + 4 + (next() % 512);
            }
            ranges.push(rs);
        }
        let dirty = || sides.iter().zip(&ranges).map(|(side, rs)| (side.as_ptr() as usize, rs.as_slice()));
        let lay = |scratch: &mut TakeScratch| -> Layout { lay_out(dirty(), scratch) };
        let mut scratch = TakeScratch::default();
        let layout = lay(&mut scratch);
        assert!(layout.at >= super::INLINE_BYTES && scratch.jobs.len() > 1);
        assert_eq!(fill_of(scratch.jobs.len(), layout.at, true), Fill::Begun);
        assert_eq!(fill_of(scratch.jobs.len(), layout.at, false), Fill::Wide);
        assert_eq!(fill_of(1, layout.at, true), Fill::Here);
        assert_eq!(fill_of(scratch.jobs.len(), super::INLINE_BYTES - 1, true), Fill::Here);
        let lines = (layout.at as usize).div_ceil(64);
        let fresh = || vec![super::PairLine([[0xA5A5_A5A5; 2]; 8]); lines];
        let bytes_of = |mem: &[super::PairLine]| -> Vec<u8> {
            // SAFETY: plain data of `lines * 64` bytes.
            unsafe { std::slice::from_raw_parts(mem.as_ptr().cast::<u8>(), layout.at as usize) }.to_vec()
        };
        // On this thread.
        let mut here = fresh();
        let base = here.as_mut_ptr() as usize;
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        for job in &scratch.jobs {
            // SAFETY: the sides live; `here` holds the layout's bytes.
            unsafe { run_job(job, &scratch.short_runs, base, avx2) };
        }
        let here = bytes_of(&here);
        // The layout itself: each copy's runs and pairs.
        for ((side, rs), copy) in sides.iter().zip(&ranges).zip(&layout.copies) {
            let mut moved = copy.runs.iter();
            let mut pairs = Vec::new();
            for &(a, b) in rs {
                if super::short(a, b - a) {
                    for off in (a..b).step_by(4) {
                        pairs.push((off as u32, u32::from_le_bytes(side[off..off + 4].try_into().unwrap())));
                    }
                } else {
                    let &(at, mem, len) = moved.next().expect("a run moved");
                    assert_eq!((at, len), (a, b - a));
                    assert!(mem.is_multiple_of(64));
                    assert_eq!(&here[mem as usize..mem as usize + len], &side[a..b]);
                }
            }
            assert!(moved.next().is_none());
            assert_eq!(copy.pairs.1 as usize, pairs.len());
            assert!(copy.pairs.0.is_multiple_of(64));
            for (i, &(off, word)) in pairs.iter().enumerate() {
                let at = copy.pairs.0 as usize + i * 8;
                let got = (
                    u32::from_le_bytes(here[at..at + 4].try_into().unwrap()),
                    u32::from_le_bytes(here[at + 4..at + 8].try_into().unwrap()),
                );
                assert_eq!(got, (off, word), "pair {i}");
            }
        }
        // On the kept threads, waited for; and begun, the scratch then
        // laid out anew while the work runs, and waited for.
        for begin in [false, true] {
            let mut scratch = TakeScratch::default();
            let again = lay(&mut scratch);
            assert_eq!(again.at, layout.at);
            let mut mem = fresh();
            let base = mem.as_mut_ptr() as usize;
            // SAFETY: as above; waited for below, before `mem` is read.
            let begun = unsafe { fill(&mut scratch, base, again.at, begin) };
            assert_eq!(begun.is_some(), begin);
            if begin {
                assert!(scratch.jobs.is_empty() && scratch.short_runs.is_empty());
                let other = lay(&mut scratch);
                assert_eq!(other.at, layout.at);
            }
            if let Some(begun) = begun {
                begun.finish();
            }
            assert!(bytes_of(&mem) == here, "begun: {begin}");
        }
    }

    #[test]
    fn scatter_multi_hlsl_compiles() {
        let single = crate::host::compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("SCATTER must compile cleanly under FXC cs_5_1");
        assert!(!single.is_empty());
        let multi = crate::host::compile(SCATTER_MULTI, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("SCATTER_MULTI must compile cleanly under FXC cs_5_1");
        assert!(!multi.is_empty());
    }

    #[test]
    fn scatter_chunks_single_buffer_uses_single_path() {
        assert!(partition_scatter_chunks(&[], MAX_DISPATCH_WORDS).is_empty());
        assert!(partition_scatter_chunks(&[make_entry(0, 0x1000, 0, 0)], MAX_DISPATCH_WORDS).is_empty());

        let one = make_entry(3, 0x1_0000, 128, 17);
        let chunks = partition_scatter_chunks(&[one], MAX_DISPATCH_WORDS);
        assert_eq!(
            chunks,
            vec![ScatterChunk::Single {
                entry: one,
                uav_barrier_before: false,
            }]
        );
    }

    #[test]
    fn scatter_chunks_two_to_eight_buffers_single_multi_chunk() {
        for n in 2..=MULTI_SLOTS {
            let mut upload = Vec::new();
            let mut entries = Vec::with_capacity(n);
            let mut expected: HashMap<u64, Vec<u32>> = HashMap::new();
            let mut actual: HashMap<u64, Vec<u32>> = HashMap::new();
            let mut expected_ends = [0u32; MULTI_SLOTS];
            let mut cum = 0u32;

            for i in 0..n {
                // Insert a simulated bulk-move gap before odd buffers to verify non-contiguous
                // 64-byte-aligned pair streams coalesce cleanly via `biases`.
                if i % 2 == 1 {
                    upload.resize(upload.len() + 192, 0xAA);
                }
                let pairs_at = upload.len() as u64;
                assert!(pairs_at.is_multiple_of(64));
                let words = (i as u32) * 5 + 3;
                let va = 0x10_0000 + (i as u64) * 0x1_0000;
                let mut exp_buf = vec![0u32; 256];
                for w in 0..words {
                    let byte_off = ((w * 3 + i as u32) % 256) * 4;
                    let val = 0xA000_0000u32 | ((i as u32) << 16) | w;
                    upload.extend_from_slice(&byte_off.to_le_bytes());
                    upload.extend_from_slice(&val.to_le_bytes());
                    exp_buf[(byte_off / 4) as usize] = val;
                }
                let padded = upload.len().next_multiple_of(64);
                upload.resize(padded, 0x55);
                entries.push(make_entry(i, va, pairs_at, words));
                expected.insert(va, exp_buf);
                actual.insert(va, vec![0u32; 256]);
                cum += words;
                expected_ends[i] = cum;
            }
            expected_ends[n..].fill(cum);

            let chunks = partition_scatter_chunks(&entries, MAX_DISPATCH_WORDS);
            assert_eq!(chunks.len(), 1, "expected 1 multi chunk for {n} buffers");
            match &chunks[0] {
                ScatterChunk::Multi {
                    count,
                    uavs,
                    uav_barrier_mask,
                    ends,
                    total_words,
                    ..
                } => {
                    assert_eq!(*count, n);
                    assert_eq!(*ends, expected_ends);
                    assert_eq!(*total_words, cum);
                    assert_eq!(*uav_barrier_mask, 0);
                    let last_va = entries[n - 1].gpu_va;
                    for (slot, &va) in uavs.iter().enumerate() {
                        let want = if slot < n { entries[slot].gpu_va } else { last_va };
                        assert_eq!(va, want, "slot {slot} UAV mismatch for n={n}");
                    }
                }
                other => panic!("expected Multi chunk for n={n}, got {other:?}"),
            }
            simulate_chunks(&chunks, &upload, &mut actual);
            assert_eq!(actual, expected, "simulated SCATTER_MULTI output mismatch for n={n}");
        }
    }

    #[test]
    fn scatter_chunks_more_than_eight_buffers_split_cleanly() {
        for &(total_bufs, expected_sizes) in &[
            (9usize, &[8usize, 1][..]),
            (10, &[8, 2]),
            (16, &[8, 8]),
            (19, &[8, 8, 3]),
        ] {
            let mut upload = Vec::new();
            let mut entries = Vec::with_capacity(total_bufs);
            let mut expected: HashMap<u64, Vec<u32>> = HashMap::new();
            let mut actual: HashMap<u64, Vec<u32>> = HashMap::new();
            for i in 0..total_bufs {
                let pairs_at = upload.len() as u64;
                let words = (i as u32 % 7) + 1;
                let va = 0x20_0000 + (i as u64) * 0x1_0000;
                let mut exp_buf = vec![0u32; 64];
                for w in 0..words {
                    let byte_off = ((w + i as u32) % 64) * 4;
                    let val = 0xB000_0000u32 | ((i as u32) << 8) | w;
                    upload.extend_from_slice(&byte_off.to_le_bytes());
                    upload.extend_from_slice(&val.to_le_bytes());
                    exp_buf[(byte_off / 4) as usize] = val;
                }
                upload.resize(upload.len().next_multiple_of(64), 0);
                entries.push(make_entry(i, va, pairs_at, words));
                expected.insert(va, exp_buf);
                actual.insert(va, vec![0u32; 64]);
            }
            let chunks = partition_scatter_chunks(&entries, MAX_DISPATCH_WORDS);
            let got_sizes: Vec<usize> = chunks
                .iter()
                .map(|c| match c {
                    ScatterChunk::Single { uav_barrier_before, .. } => {
                        assert!(!uav_barrier_before);
                        1
                    }
                    ScatterChunk::Multi {
                        count,
                        uav_barrier_mask,
                        ..
                    } => {
                        assert_eq!(*uav_barrier_mask, 0);
                        *count
                    }
                })
                .collect();
            assert_eq!(got_sizes.as_slice(), expected_sizes, "bad split for {total_bufs} buffers");
            simulate_chunks(&chunks, &upload, &mut actual);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn scatter_chunks_duplicate_buffers_never_alias_and_emit_barriers() {
        const VA_A: u64 = 0xA0_0000;
        const VA_B: u64 = 0xB0_0000;
        const VA_C: u64 = 0xC0_0000;

        // Adjacent duplicate `[A, A]` -> two Single chunks with UAV barrier before the second.
        let dup_pair = [make_entry(0, VA_A, 0, 4), make_entry(1, VA_A, 64, 6)];
        let chunks = partition_scatter_chunks(&dup_pair, MAX_DISPATCH_WORDS);
        assert_eq!(
            chunks,
            vec![
                ScatterChunk::Single {
                    entry: dup_pair[0],
                    uav_barrier_before: false,
                },
                ScatterChunk::Single {
                    entry: dup_pair[1],
                    uav_barrier_before: true,
                },
            ]
        );

        // Interleaved duplicate `[A, B, A, C]` -> `[Multi(A, B), Multi(A, C)]`, barrier on slot 0 (A).
        let mut upload = Vec::new();
        let mut push_pairs = |pairs: &[(u32, u32)]| -> (u64, u32) {
            let at = upload.len() as u64;
            for &(off, val) in pairs {
                upload.extend_from_slice(&off.to_le_bytes());
                upload.extend_from_slice(&val.to_le_bytes());
            }
            upload.resize(upload.len().next_multiple_of(64), 0);
            (at, pairs.len() as u32)
        };
        let (a0_at, a0_w) = push_pairs(&[(0, 0x1111), (4, 0x2222)]);
        let (b0_at, b0_w) = push_pairs(&[(8, 0x3333)]);
        let (a1_at, a1_w) = push_pairs(&[(4, 0x9999), (12, 0x4444)]);
        let (c0_at, c0_w) = push_pairs(&[(0, 0x5555)]);
        let entries = [
            make_entry(0, VA_A, a0_at, a0_w),
            make_entry(1, VA_B, b0_at, b0_w),
            make_entry(2, VA_A, a1_at, a1_w),
            make_entry(3, VA_C, c0_at, c0_w),
        ];
        let chunks = partition_scatter_chunks(&entries, MAX_DISPATCH_WORDS);
        assert_eq!(chunks.len(), 2);
        match (&chunks[0], &chunks[1]) {
            (
                ScatterChunk::Multi {
                    count: c0,
                    uavs: u0,
                    uav_barrier_mask: m0,
                    ends: e0,
                    ..
                },
                ScatterChunk::Multi {
                    count: c1,
                    uavs: u1,
                    uav_barrier_mask: m1,
                    ends: e1,
                    ..
                },
            ) => {
                assert_eq!((*c0, *m0), (2, 0));
                assert_eq!(&u0[..2], &[VA_A, VA_B]);
                assert_eq!(*e0, [2, 3, 3, 3, 3, 3, 3, 3]);
                assert_eq!((*c1, *m1), (2, 0b01));
                assert_eq!(&u1[..2], &[VA_A, VA_C]);
                assert_eq!(*e1, [2, 3, 3, 3, 3, 3, 3, 3]);
            }
            other => panic!("expected two Multi chunks, got {other:?}"),
        }
        let mut dsts = HashMap::from([
            (VA_A, vec![0u32; 8]),
            (VA_B, vec![0u32; 8]),
            (VA_C, vec![0u32; 8]),
        ]);
        simulate_chunks(&chunks, &upload, &mut dsts);
        // Second write to `VA_A` offset 4 (`0x9999`) deterministically overwrites `0x2222`.
        assert_eq!(&dsts[&VA_A][..4], &[0x1111, 0x9999, 0, 0x4444]);
        assert_eq!(&dsts[&VA_B][..4], &[0, 0, 0x3333, 0]);
        assert_eq!(&dsts[&VA_C][..4], &[0x5555, 0, 0, 0]);

        // Duplicate separated across an 8-buffer chunk boundary `[B0..B7, B8, B0]`:
        // chunk 1 must flag slot 1 (`B0`) for a UAV barrier.
        let mut cross = Vec::new();
        for i in 0..9usize {
            cross.push(make_entry(i, 0x1000 + (i as u64) * 0x100, (i as u64) * 64, 2));
        }
        cross.push(make_entry(9, 0x1000, 9 * 64, 3));
        let chunks = partition_scatter_chunks(&cross, MAX_DISPATCH_WORDS);
        assert_eq!(chunks.len(), 2);
        match &chunks[1] {
            ScatterChunk::Multi {
                count,
                uavs,
                uav_barrier_mask,
                ..
            } => {
                assert_eq!(*count, 2);
                assert_eq!(&uavs[..2], &[0x1800, 0x1000]);
                assert_eq!(*uav_barrier_mask, 0b10);
            }
            other => panic!("expected Multi chunk with barrier on slot 1, got {other:?}"),
        }
    }

    #[test]
    fn scatter_chunks_dispatch_limit_and_u32_span_splits() {
        // Entry exceeding `max_words` runs on the `Single` path while surrounding entries stay separate.
        let entries = [
            make_entry(0, 0x1000, 0, 50),
            make_entry(1, 0x2000, 512, 150),
            make_entry(2, 0x3000, 2048, 40),
        ];
        let chunks = partition_scatter_chunks(&entries, 100);
        assert_eq!(chunks.len(), 3);
        assert!(matches!(chunks[0], ScatterChunk::Single { entry, .. } if entry == entries[0]));
        assert!(matches!(chunks[1], ScatterChunk::Single { entry, .. } if entry == entries[1]));
        assert!(matches!(chunks[2], ScatterChunk::Single { entry, .. } if entry == entries[2]));

        // Sum exceeding `max_words` flushes before overflowing and coalesces subsequent entries.
        let entries = [
            make_entry(0, 0x1000, 0, 70),
            make_entry(1, 0x2000, 1024, 60),
            make_entry(2, 0x3000, 2048, 30),
        ];
        let chunks = partition_scatter_chunks(&entries, 100);
        assert_eq!(chunks.len(), 2);
        assert!(matches!(chunks[0], ScatterChunk::Single { entry, .. } if entry == entries[0]));
        assert!(matches!(chunks[1], ScatterChunk::Multi { count: 2, total_words: 90, .. }));

        // Pairs separated by > 4 GiB split, while two high-offset entries (> 4 GiB) coalesce via `min_at`.
        const FIVE_GIB: u64 = 5u64 << 30;
        let entries = [
            make_entry(0, 0x1000, 0, 4),
            make_entry(1, 0x2000, FIVE_GIB, 5),
            make_entry(2, 0x3000, FIVE_GIB + 128, 7),
        ];
        let chunks = partition_scatter_chunks(&entries, MAX_DISPATCH_WORDS);
        assert_eq!(chunks.len(), 2);
        assert!(matches!(chunks[0], ScatterChunk::Single { entry, .. } if entry == entries[0]));
        match &chunks[1] {
            ScatterChunk::Multi {
                count,
                min_at,
                ends,
                biases,
                total_words,
                ..
            } => {
                assert_eq!(*count, 2);
                assert_eq!(*min_at, FIVE_GIB);
                assert_eq!(*total_words, 12);
                assert_eq!(*ends, [5, 12, 12, 12, 12, 12, 12, 12]);
                assert_eq!(biases[0], 0);
                // Slot 1 starts at `tid = 5`, `rel_at = 128`, so `bias = 128 - 5*8 = 88`.
                assert_eq!(biases[1], 88);
                assert_eq!(biases[1].wrapping_add(5 * 8), 128);
            }
            other => panic!("expected high-offset Multi chunk, got {other:?}"),
        }
    }
}
