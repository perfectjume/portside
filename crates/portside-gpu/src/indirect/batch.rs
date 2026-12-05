//! Clamps of many executions in one pass: the arguments of every indirect
//! execution between two points where they may change are bounded together,
//! at the first of them.
//!
//! The executions that come after it are not known yet when the pass is
//! recorded, so it reads what to clamp from a table of jobs in upload
//! memory, which the CPU goes on filling while the list is recorded: the
//! pass is as wide as the table and its threads past the count do nothing.
//! Plain single-arg executions that ask for a record already in the table
//! read the same clamped one; multi-argument executions (`place_multi`)
//! carry inline root-argument payloads in `jobs[PAYLOAD_BASE..]` and land in
//! contiguous variable-stride slots so consecutive executions (including
//! repeated tile-class records with varying root args) merge into one
//! multi-arg `ExecuteIndirect`.
//!
//! What the records charge the list's budget is as for records clamped
//! alone, times the executions that read them.

use windows::Win32::Graphics::Direct3D12::*;

use super::{Clamp, uav_barrier};
use crate::host::transition;

/// The jobs of one pass.
pub(crate) const JOBS: u32 = 1024;
/// Byte offset inside the `jobs` upload buffer where inline multi-arg root
/// payloads start (`16` B count header + `1024 * 16` B job headers, 16-byte aligned).
pub(crate) const PAYLOAD_BASE: u32 = 16 + 16 * JOBS;
const _: () = assert!(PAYLOAD_BASE == 16_400);
/// Bytes reserved for inline multi-arg root payloads (`114,672` B = `28,668` dwords),
/// bringing `TABLE_MULTI` to exactly `128 KiB`.
pub(crate) const PAYLOAD_BYTES: u32 = (128 << 10) - PAYLOAD_BASE;
const _: () = assert!(PAYLOAD_BYTES == 114_672);
/// The bytes of a plain table in upload memory: the count, then the jobs.
pub(crate) const TABLE: u64 = PAYLOAD_BASE as u64;
/// The bytes of a multi-arg table in upload memory (`128 KiB` exact).
pub(crate) const TABLE_MULTI: u64 = (PAYLOAD_BASE + PAYLOAD_BYTES) as u64;
/// The bytes of a plain clamped record's place in the scratch buffer.
pub(crate) const SLOT: u32 = 32;
/// Per-batch scratch slice size when multi-arg merging is disabled (`32 KiB`).
pub(crate) const DST_BYTES_PLAIN: u32 = JOBS * SLOT;
/// Per-batch scratch slice size when multi-arg merging is enabled (`128 KiB`).
pub(crate) const DST_BYTES_MULTI: u32 = 128 << 10;
/// Tail slack reserved at the end of every batch scratch slice so strided
/// 1-arg execution at `run.at + payload_bytes` stays within buffer bounds.
pub(crate) const DST_TAIL_SLACK: u32 = 256;
/// The source buffers a pass can read (16 root SRVs + `jobs` SRV + 2 UAVs =
/// 38 root-signature dwords <= D3D12's 64-dword limit).
pub(crate) const SOURCES: usize = 16;
/// The most executions charged by one job: the most a record costs (2^26)
/// as often still fits 32 bits.
pub(crate) const TIMES: u32 = 31;

/// Per-batch scratch slice size in device-local memory.
pub(crate) fn dst_bytes() -> u32 {
    if super::merge::multi_on() {
        DST_BYTES_MULTI
    } else {
        DST_BYTES_PLAIN
    }
}

/// Per-batch job table size in upload memory.
pub(crate) fn table_bytes() -> u64 {
    if super::merge::multi_on() {
        TABLE_MULTI
    } else {
        TABLE
    }
}

/// Encodes `job.w` for a multi-arg payload at `dword_offset` from `PAYLOAD_BASE`
/// with `dwords` 32-bit words (`0..=64`).
#[inline]
pub(crate) fn payload_word(dword_offset: u32, dwords: u32) -> u32 {
    debug_assert!(dword_offset < (1 << 24) && dwords <= 64);
    dword_offset | (dwords << 24)
}

pub(crate) const SOURCE: &str = r#"
#define RS "SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), SRV(t5), SRV(t6), SRV(t7), SRV(t8), SRV(t9), SRV(t10), SRV(t11), SRV(t12), SRV(t13), SRV(t14), SRV(t15), SRV(t16), UAV(u0), UAV(u1)"
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
ByteAddressBuffer src4 : register(t4);
ByteAddressBuffer src5 : register(t5);
ByteAddressBuffer src6 : register(t6);
ByteAddressBuffer src7 : register(t7);
ByteAddressBuffer src8 : register(t8);
ByteAddressBuffer src9 : register(t9);
ByteAddressBuffer src10 : register(t10);
ByteAddressBuffer src11 : register(t11);
ByteAddressBuffer src12 : register(t12);
ByteAddressBuffer src13 : register(t13);
ByteAddressBuffer src14 : register(t14);
ByteAddressBuffer src15 : register(t15);
// The count, 12 bytes of nothing, then per job: source (bits 0-3), kind
// (4-7), words (8-11) and the executions that read it (16-31); the
// record's offset in the source; its place in the scratch buffer; inline
// payload dword offset from PAYLOAD_BASE (bits 0-23) and dword count
// (bits 24-31; 0 = none).
ByteAddressBuffer jobs : register(t16);
RWByteAddressBuffer dst_args : register(u0);
RWByteAddressBuffer budget : register(u1);
// Matches `crate::indirect::BUDGET` (`1u << 27`).
static const uint BUDGET = 1u << 27;
static const uint GROUPS = 1u << 20;
static const uint PAYLOAD_BASE = 16400u;
groupshared uint costs[64];
groupshared uint red_lo[64];
groupshared uint red_hi[64];
groupshared uint red_max[64];
groupshared uint red_ask_max[64];
groupshared uint red_ask_sum[64];
groupshared uint fits[64];
groupshared uint group_all_fit;
#define LOAD_SRC(S) \
    if (words >= 4u) { r0 = S.Load4(at); if (words == 5u) r4 = S.Load(at + 16u); } \
    else if (words == 3u) { r0.xyz = S.Load3(at); }
void load_record(uint source, uint at, uint words, out uint4 r0, out uint r4) {
    r0 = uint4(0, 0, 0, 0);
    r4 = 0u;
    switch (source) {
        case 0u:  LOAD_SRC(src0);  break;
        case 1u:  LOAD_SRC(src1);  break;
        case 2u:  LOAD_SRC(src2);  break;
        case 3u:  LOAD_SRC(src3);  break;
        case 4u:  LOAD_SRC(src4);  break;
        case 5u:  LOAD_SRC(src5);  break;
        case 6u:  LOAD_SRC(src6);  break;
        case 7u:  LOAD_SRC(src7);  break;
        case 8u:  LOAD_SRC(src8);  break;
        case 9u:  LOAD_SRC(src9);  break;
        case 10u: LOAD_SRC(src10); break;
        case 11u: LOAD_SRC(src11); break;
        case 12u: LOAD_SRC(src12); break;
        case 13u: LOAD_SRC(src13); break;
        case 14u: LOAD_SRC(src14); break;
        default:  LOAD_SRC(src15); break;
    }
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
    uint count = jobs.Load(0);
    uint first = gid.x * 64u;
    // Uniform group-level early exit before any LDS write or barrier.
    if (first >= count) {
        return;
    }
    bool active = id.x < count;
    uint4 job = uint4(0, 0, 0, 0);
    uint4 rec0 = uint4(0, 0, 0, 0);
    uint rec4 = 0u;
    uint cost = 0u;
    uint asked = 0u;
    uint kind = 0u;
    uint words = 0u;
    // As the clamp of one execution (`super::SOURCE`) bounds them.
    if (active) {
        job = jobs.Load4(16u + id.x * 16u);
        kind = (job.x >> 4) & 15u;
        words = min((job.x >> 8) & 15u, 5u);
        load_record(job.x & 15u, job.y, words, rec0, rec4);
        if (kind <= 1u) {
            if (rec0.x >= (1u << 23)) {
                rec0.x = 0u;
                rec0.y = 0u;
            }
            rec0.y = min(rec0.y, (1u << 26) / max(rec0.x, 1u));
            cost = rec0.x * rec0.y;
        } else if (kind == 2u) {
            uint3 g = rec0.xyz;
            g = min(g, uint3(g.x <= WIDEST ? WIDEST : 65535u, 65535u, 65535u));
            if ((g.y != 0u && g.x > GROUPS / g.y) || (g.z != 0u && g.x * g.y > GROUPS / g.z)) {
                g = uint3(0, 0, 0);
            }
            cost = g.x * g.y * g.z * 64u;
            rec0.xyz = g;
        } else {
            if (rec0.x > 65535u) {
                rec0.xyz = uint3(0, 0, 0);
            }
            asked = rec0.x;
            rec0.y = min(rec0.y, 1u);
            rec0.z = min(rec0.z, 1u);
            cost = rec0.x * rec0.y * rec0.z * 128u;
        }
        cost *= job.x >> 16;
    }
    costs[gi] = cost;
    red_lo[gi] = cost;
    red_hi[gi] = 0u;
    red_max[gi] = cost;
    red_ask_max[gi] = asked;
    red_ask_sum[gi] = asked;
    GroupMemoryBarrierWithGroupSync();

    // 6-step parallel tree reduction across 64 lanes with exact 64-bit carry
    // (steps 32, 16, 8, 4, 2 here; final step 1 combined on lane 0 below).
    if (gi < 32u) {
        uint a = red_lo[gi];
        uint sum = a + red_lo[gi + 32u];
        red_lo[gi] = sum;
        red_hi[gi] = (sum < a) ? 1u : 0u;
        red_max[gi] = max(red_max[gi], red_max[gi + 32u]);
        red_ask_max[gi] = max(red_ask_max[gi], red_ask_max[gi + 32u]);
        red_ask_sum[gi] = red_ask_sum[gi] + red_ask_sum[gi + 32u];
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi < 16u) {
        uint a = red_lo[gi];
        uint sum = a + red_lo[gi + 16u];
        red_lo[gi] = sum;
        red_hi[gi] = red_hi[gi] + red_hi[gi + 16u] + ((sum < a) ? 1u : 0u);
        red_max[gi] = max(red_max[gi], red_max[gi + 16u]);
        red_ask_max[gi] = max(red_ask_max[gi], red_ask_max[gi + 16u]);
        red_ask_sum[gi] = red_ask_sum[gi] + red_ask_sum[gi + 16u];
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi < 8u) {
        uint a = red_lo[gi];
        uint sum = a + red_lo[gi + 8u];
        red_lo[gi] = sum;
        red_hi[gi] = red_hi[gi] + red_hi[gi + 8u] + ((sum < a) ? 1u : 0u);
        red_max[gi] = max(red_max[gi], red_max[gi + 8u]);
        red_ask_max[gi] = max(red_ask_max[gi], red_ask_max[gi + 8u]);
        red_ask_sum[gi] = red_ask_sum[gi] + red_ask_sum[gi + 8u];
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi < 4u) {
        uint a = red_lo[gi];
        uint sum = a + red_lo[gi + 4u];
        red_lo[gi] = sum;
        red_hi[gi] = red_hi[gi] + red_hi[gi + 4u] + ((sum < a) ? 1u : 0u);
        red_max[gi] = max(red_max[gi], red_max[gi + 4u]);
        red_ask_max[gi] = max(red_ask_max[gi], red_ask_max[gi + 4u]);
        red_ask_sum[gi] = red_ask_sum[gi] + red_ask_sum[gi + 4u];
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi < 2u) {
        uint a = red_lo[gi];
        uint sum = a + red_lo[gi + 2u];
        red_lo[gi] = sum;
        red_hi[gi] = red_hi[gi] + red_hi[gi + 2u] + ((sum < a) ? 1u : 0u);
        red_max[gi] = max(red_max[gi], red_max[gi + 2u]);
        red_ask_max[gi] = max(red_ask_max[gi], red_ask_max[gi + 2u]);
        red_ask_sum[gi] = red_ask_sum[gi] + red_ask_sum[gi + 2u];
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0u) {
        uint a = red_lo[0];
        uint total_lo = a + red_lo[1];
        uint total_hi = red_hi[0] + red_hi[1] + ((total_lo < a) ? 1u : 0u);
        uint biggest = max(red_max[0], red_max[1]);
        uint total_ask_max = max(red_ask_max[0], red_ask_max[1]);
        uint total_ask_sum = red_ask_sum[0] + red_ask_sum[1];
        uint n = min(64u, count - first);
        uint refused = 0u;
        group_all_fit = 0u;

        if (total_hi == 0u && total_lo == 0u) {
            group_all_fit = 1u;
        } else if (total_hi == 0u && total_lo <= BUDGET && count <= 1024u) {
            // Lock-free single-atomic fast path: at most 16 groups * 2^27 = 2^31,
            // so `BUDGET + 16 * BUDGET = 0x8800_0000 < u32::MAX` (never wraps u32).
            uint before;
            budget.InterlockedAdd(0, total_lo, before);
            if (before <= BUDGET && (BUDGET - before) >= total_lo) {
                group_all_fit = 1u;
            } else {
                // Rare overflow / contention fallback: allocate `[before, BUDGET)`
                // sequentially in lane order and return any unused reservation so
                // `budget[0]` stays exact (<= BUDGET) for both REST=0 and REST=1.
                uint avail = (before < BUDGET) ? (BUDGET - before) : 0u;
                uint used = 0u;
                for (uint k = 0u; k < n; k++) {
                    uint c = costs[k];
                    uint fit = 1u;
                    if (c > 0u) {
                        if (avail >= c) {
                            avail -= c;
                            used += c;
                        } else {
                            fit = 0u;
                            refused += 1u;
                            used += REST ? avail : 0u;
                            avail = REST ? 0u : avail;
                        }
                    }
                    fits[k] = fit;
                }
                uint unused = total_lo - used;
                if (unused > 0u) {
                    uint dummy;
                    budget.InterlockedAdd(0, 0u - unused, dummy);
                }
            }
        } else {
            // Group sum > BUDGET or replay batch > 1024 jobs: exact saturating CAS.
            uint before;
            budget.InterlockedOr(0, 0, before);
            bool fast_fit = false;
            [allow_uav_condition]
            while (before < BUDGET) {
                uint next;
                if (total_hi == 0u && total_lo <= BUDGET && (BUDGET - before) >= total_lo) {
                    next = before + total_lo;
                    uint prev;
                    budget.InterlockedCompareExchange(0, before, next, prev);
                    if (prev == before) {
                        fast_fit = true;
                        break;
                    }
                    before = prev;
                    continue;
                }
                next = before;
                for (uint j = 0u; j < n; j++) {
                    uint c = costs[j];
                    if (c > 0u && next < BUDGET) {
                        next = (BUDGET - next < c) ? (REST ? BUDGET : next) : (next + c);
                    }
                }
                if (next == before) {
                    break;
                }
                uint prev;
                budget.InterlockedCompareExchange(0, before, next, prev);
                if (prev == before) {
                    break;
                }
                before = prev;
            }
            if (fast_fit) {
                group_all_fit = 1u;
            } else {
                uint at = before;
                for (uint k = 0u; k < n; k++) {
                    uint c = costs[k];
                    uint fit = 1u;
                    if (c > 0u) {
                        fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                        at = (at >= BUDGET || BUDGET - at < c) ? (REST ? BUDGET : at) : (at + c);
                        refused += 1u - fit;
                    }
                    fits[k] = fit;
                }
            }
        }

        // Diagnostics: refused records, largest big cost, and mesh group stats.
        uint told;
        if (refused > 0u) {
            budget.InterlockedAdd(12, refused, told);
        }
        if (biggest >= (1u << 22)) {
            budget.InterlockedMax(16, biggest, told);
        }
        if (total_ask_sum > 0u) {
            budget.InterlockedMax(4, total_ask_max, told);
            budget.InterlockedAdd(8, total_ask_sum, told);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (!active) {
        return;
    }
    if (group_all_fit == 0u && fits[gi] == 0u) {
        rec0.x = 0u;
        rec0.y = 0u;
        if (kind > 1u) {
            rec0.z = 0u;
        }
    }
    uint payload_dwords = job.w >> 24;
    uint dst_at = job.z;
    if (payload_dwords > 0u) {
        uint src_pay = PAYLOAD_BASE + (job.w & 0x00ffffffu) * 4u;
        uint pay_bytes = payload_dwords * 4u;
        uint off = 0u;
        for (; off + 16u <= pay_bytes; off += 16u) {
            dst_args.Store4(dst_at + off, jobs.Load4(src_pay + off));
        }
        for (; off < pay_bytes; off += 4u) {
            dst_args.Store(dst_at + off, jobs.Load(src_pay + off));
        }
        dst_at += pay_bytes;
    }
    if (words >= 4u) {
        dst_args.Store4(dst_at, rec0);
        if (words == 5u) {
            dst_args.Store(dst_at + 16u, rec4);
        }
    } else if (words == 3u) {
        dst_args.Store3(dst_at, rec0.xyz);
    }
}
"#;

/// The words of a record of `kind` (PC argument numbering).
pub(crate) fn words(kind: u32) -> Option<u32> {
    super::min_stride(kind).map(|bytes| bytes / 4)
}

/// A job's first word.
pub(crate) fn job(source: u32, kind: u32, times: u32) -> u32 {
    debug_assert!(source < SOURCES as u32);
    source | (kind << 4) | (words(kind).unwrap_or(0) << 8) | (times << 16)
}

/// The jobs of a pass as the CPU fills them ([`SOURCE`]), and where it
/// keeps which record is where.
#[derive(Default)]
pub(crate) struct Table {
    /// The table in upload memory (`TABLE` or `TABLE_MULTI` bytes).
    at: usize,
    /// The place of the first clamped record in the scratch buffer.
    base: u32,
    /// Usable byte capacity of this batch's scratch slice (`slice - DST_TAIL_SLACK`).
    dst_cap: u32,
    /// Bytes allocated so far within `[base .. base + dst_cap)`.
    dst_used: u32,
    /// Capacity of the inline payload region in 32-bit dwords (`0` for plain tables).
    payload_cap: u32,
    /// Payload dwords written so far.
    payload_used: u32,
    /// The host copies it can read, by number ([`crate::shadow::Shadow::id`];
    /// 0: none).
    sources: [u64; SOURCES],
    /// How many executions each job is charged for so far.
    times: Vec<u32>,
    /// Plain (`payload_dwords == 0`) deduplication: `(source, offset, kind) -> (job_index, dst_offset)`.
    known: std::collections::HashMap<
        (u32, u32, u32),
        (u32, u32),
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
}

impl Table {
    /// A table at `at`, with no job yet.
    ///
    /// # Safety
    /// `at` is at least `TABLE` bytes (or `TABLE_MULTI` when `payload_cap > 0`)
    /// of mapped upload memory, 4-byte aligned, that lives until the list that
    /// reads it is recorded and is not run before.
    pub(crate) unsafe fn new(
        at: *mut u8,
        base: u32,
        dst_cap: u32,
        payload_cap: u32,
        sources: [u64; SOURCES],
    ) -> Table {
        // SAFETY: the caller guarantees `at` is live 4-byte-aligned upload memory.
        unsafe { at.cast::<u32>().write_volatile(0) };
        Table {
            at: at as usize,
            base,
            dst_cap,
            payload_cap,
            sources,
            ..Table::default()
        }
    }

    /// Byte offset in the scratch buffer where the next newly allocated job will land.
    #[inline]
    pub(crate) fn next_dst_offset(&self) -> u64 {
        u64::from(self.base + self.dst_used)
    }

    /// Remaining job slots available in this batch table.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn remaining_jobs(&self) -> u32 {
        JOBS.saturating_sub(self.times.len() as u32)
    }

    /// Remaining destination scratch bytes available in this batch slice.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn remaining_dst_bytes(&self) -> u32 {
        self.dst_cap.saturating_sub(self.dst_used)
    }

    /// Remaining inline multi-arg payload dwords available in this batch table.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn remaining_payload_dwords(&self) -> u32 {
        self.payload_cap.saturating_sub(self.payload_used)
    }

    /// Byte offset where a plain `place(id, offset, kind)` would land
    /// (reusing an existing deduplicated slot when `known` hits with `times < TIMES`,
    /// otherwise `self.next_dst_offset()`).
    pub(crate) fn preview_plain_offset(&self, id: u64, offset: u64, kind: u32) -> Option<u64> {
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(words(kind)? * 4)?;
        if let Some(&(i, dst_at)) = self.known.get(&(source, offset, kind))
            && self.times[i as usize] < TIMES
        {
            return Some(u64::from(dst_at));
        }
        if (self.times.len() as u32) < JOBS
            && self.dst_used.checked_add(SLOT).is_some_and(|end| end <= self.dst_cap)
        {
            Some(self.next_dst_offset())
        } else {
            None
        }
    }

    /// Whether a plain 32-byte job for `(id, offset, kind)` can be placed without opening a new batch.
    pub(crate) fn can_place(&self, id: u64, offset: u64, kind: u32) -> bool {
        self.preview_plain_offset(id, offset, kind).is_some()
    }

    /// Whether a multi-argument job (`stride` bytes, `payload_dwords` prefix words) fits in this batch.
    pub(crate) fn can_place_multi(
        &self,
        id: u64,
        offset: u64,
        kind: u32,
        stride: u32,
        payload_dwords: u32,
    ) -> bool {
        if self.sources.iter().all(|&s| s != id) {
            return false;
        }
        let Some(offset) = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4)) else {
            return false;
        };
        let Some(w) = words(kind) else {
            return false;
        };
        if offset.checked_add(w * 4).is_none() {
            return false;
        }
        if payload_dwords > 64 || !stride.is_multiple_of(4) || stride < (payload_dwords + w) * 4 {
            return false;
        }
        (self.times.len() as u32) < JOBS
            && self
                .dst_used
                .checked_add(stride)
                .is_some_and(|end| end <= self.dst_cap)
            && self
                .payload_used
                .checked_add(payload_dwords)
                .is_some_and(|end| end <= self.payload_cap)
    }

    /// Places a plain single-argument 32-byte clamped record (deduplicating via `known`).
    pub(crate) fn place(&mut self, id: u64, offset: u64, kind: u32) -> Option<u64> {
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(words(kind)? * 4)?;
        let key = (source, offset, kind);
        let table = self.at as *mut u32;
        if let Some(&(i, dst_at)) = self.known.get(&key)
            && self.times[i as usize] < TIMES
        {
            self.times[i as usize] += 1;
            // SAFETY: the job's own word inside table upload memory.
            unsafe {
                table
                    .add(4 + 4 * i as usize)
                    .write_volatile(job(source, kind, self.times[i as usize]));
            }
            return Some(u64::from(dst_at));
        }
        let i = self.times.len() as u32;
        let dst_end = self.dst_used.checked_add(SLOT)?;
        if i == JOBS || dst_end > self.dst_cap {
            return None;
        }
        let dst_at = self.base + self.dst_used;
        self.dst_used = dst_end;
        self.times.push(1);
        self.known.insert(key, (i, dst_at));
        // SAFETY: inside table upload memory (`i < JOBS`).
        unsafe {
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(job(source, kind, 1));
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(dst_at);
            to.add(3).write_volatile(0);
            table.write_volatile(i + 1);
        }
        Some(u64::from(dst_at))
    }

    /// Places a multi-argument record (`payload` prefix + clamped action) at the next
    /// contiguous `stride`-byte slot. Does NOT deduplicate via `known` so consecutive
    /// executions reading the same source record (e.g. tile classes) stay contiguous.
    pub(crate) fn place_multi(
        &mut self,
        id: u64,
        offset: u64,
        kind: u32,
        stride: u32,
        payload: &[u32],
    ) -> Option<u64> {
        let payload_dwords = u32::try_from(payload.len()).ok()?;
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        let w = words(kind)?;
        offset.checked_add(w * 4)?;
        if payload_dwords > 64 || !stride.is_multiple_of(4) || stride < (payload_dwords + w) * 4 {
            return None;
        }
        let i = self.times.len() as u32;
        let dst_end = self.dst_used.checked_add(stride)?;
        let pay_end = self.payload_used.checked_add(payload_dwords)?;
        if i == JOBS || dst_end > self.dst_cap || pay_end > self.payload_cap {
            return None;
        }
        let dst_at = self.base + self.dst_used;
        let pay_off = self.payload_used;
        self.dst_used = dst_end;
        self.payload_used = pay_end;
        self.times.push(1);
        let table = self.at as *mut u32;
        // SAFETY: `pay_off + payload_dwords <= payload_cap` and `i < JOBS` inside `TABLE_MULTI`.
        unsafe {
            if !payload.is_empty() {
                let pay_dst = table.add((PAYLOAD_BASE / 4 + pay_off) as usize);
                std::ptr::copy_nonoverlapping(payload.as_ptr(), pay_dst, payload.len());
            }
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(job(source, kind, 1));
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(dst_at);
            to.add(3).write_volatile(if payload_dwords > 0 {
                payload_word(pay_off, payload_dwords)
            } else {
                0
            });
            table.write_volatile(i + 1);
        }
        Some(u64::from(dst_at))
    }
}

/// Records the pass over the table at `jobs` (a host address) into `dst` on a raw
/// command list (used by WARP/GPU unit tests).
#[cfg(test)]
pub(super) fn record(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
) {
    let after = transition(
        dst,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    // SAFETY: an open list; our root signature and pipeline; live buffers:
    // the sources and the table are read in the common state (promoted).
    unsafe {
        l.ResourceBarrier(&[
            uav_barrier(),
            transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 2, budget);
        l.Dispatch(JOBS.div_ceil(64), 1, 1);
        l.ResourceBarrier(&[after]);
    }
}

/// Records the batched clamp pass on a [`crate::host::HostList`], emitting a
/// stage-scoped `D3D12_GLOBAL_BARRIER` selected by `pre_sync` when Enhanced
/// Barriers are available (falling back to `UAV(NULL)` otherwise), relying on
/// D3D12 implicit `COMMON -> UNORDERED_ACCESS` buffer promotion whenever
/// `before == COMMON` (avoiding a split `ResourceBarrier` + `Barrier` pair),
/// and either queuing `dst`'s `UNORDERED_ACCESS -> INDIRECT_ARGUMENT`
/// transition (`defer_after = true`, coalescing with `bind()` transitions in
/// `draw.rs`'s `before_gpu_work()`) or emitting it immediately.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_on_list(
    c: &Clamp,
    list: &crate::host::HostList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
    pre_sync: super::ClampPreSync,
    defer_after: bool,
) {
    let l = &list.list;
    #[cfg(feature = "diagnostics")]
    let waits = crate::copystat::barrier_test() & 2 == 0;
    #[cfg(not(feature = "diagnostics"))]
    let waits = true;
    // Buffers in `COMMON` implicitly promote to `UNORDERED_ACCESS` on the
    // clamp `Dispatch` UAV write, eliminating an extra legacy `ResourceBarrier`
    // call ahead of the Enhanced `Barrier` on Batches 0..BATCH_RING.
    let need_pre = before != D3D12_RESOURCE_STATE_COMMON;
    let after = transition(
        dst,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    if crate::host::barrier_batch_on() {
        let mut waited = None;
        if waits {
            if list.enhanced_barriers_on() {
                let (sync_before, sync_after, access_before, access_after) =
                    super::pre_sync_tuple(pre_sync);
                waited = Some(list.request_enhanced_global(sync_before, sync_after, access_before, access_after));
            } else {
                waited = Some(list.uav_dirty());
                list.request_uav_barrier(None);
            }
        }
        super::note_pass(true, pre_sync, waited, need_pre);
        if need_pre {
            list.queue_transition(transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        }
        list.before_gpu_work();
    } else {
        list.before_gpu_work();
        super::note_pass(true, pre_sync, waits.then_some(true), need_pre);
        if waits && need_pre {
            let pre = transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            // SAFETY: an open list; live `dst` in state `before`.
            unsafe { l.ResourceBarrier(&[uav_barrier(), pre]) };
        } else if waits {
            // SAFETY: an open list.
            unsafe { l.ResourceBarrier(&[uav_barrier()]) };
        } else if need_pre {
            let pre = transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            // SAFETY: an open list; live `dst` in state `before`.
            unsafe { l.ResourceBarrier(&[pre]) };
        }
    }
    // SAFETY: an open list; our root signature and pipeline; live buffers:
    // the sources and the table are read in the common state (promoted), and
    // `dst` is either already in `UNORDERED_ACCESS` or implicitly promoted
    // from `COMMON` by this dispatch.
    unsafe {
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 2, budget);
        l.Dispatch(JOBS.div_ceil(64), 1, 1);
    }
    // Mark compute UAV dirty so any subsequent clamp/batch synchronizes
    // against this pass's `InterlockedAdd` writes to `budget`.
    list.mark_uav_dirty_stage(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32);
    if defer_after && crate::host::barrier_batch_on() {
        // Coalesce `dst: UNORDERED_ACCESS -> INDIRECT_ARGUMENT` with pending
        // `bind()` texture/target transitions in the caller's `before_gpu_work()`.
        list.queue_transition(after);
    } else {
        // Emit immediately for callers that issue `ExecuteIndirect` without
        // calling `before_gpu_work()` again.
        // SAFETY: an open list; `dst` is in `UNORDERED_ACCESS`.
        unsafe { l.ResourceBarrier(&[after]) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn place_multi_allocates_contiguously_and_interoperates_with_plain() {
        let mut memory = vec![0xffff_ffffu32; TABLE_MULTI as usize / 4 + 1];
        let base = 4096u32;
        let dst_cap = 256u32;
        let payload_cap = 16u32;
        let mut sources = [0u64; SOURCES];
        sources[0] = 7;
        sources[1] = 9;
        // SAFETY: `memory` holds `TABLE_MULTI` bytes and outlives `t`.
        let mut t = unsafe {
            Table::new(
                memory.as_mut_ptr().cast(),
                base,
                dst_cap,
                payload_cap,
                sources,
            )
        };
        assert_eq!(t.next_dst_offset(), u64::from(base));
        assert_eq!(
            (t.remaining_jobs(), t.remaining_dst_bytes(), t.remaining_payload_dwords()),
            (JOBS, dst_cap, payload_cap)
        );

        // Repeated identical `(source, offset, kind)` multi-arg records must NOT deduplicate!
        let p0 = [0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0x4444_4444];
        let p1 = [0xaaaa_aaaau32, 0xbbbb_bbbb, 0xcccc_cccc, 0xdddd_dddd];
        let stride = 4 * 4 + 12; // 4 payload dwords + 3 dispatch dwords = 28 bytes
        assert!(t.can_place_multi(7, 64, 2, stride, 4));
        assert_eq!(t.place_multi(7, 64, 2, stride, &p0), Some(u64::from(base)));
        assert_eq!(
            t.place_multi(7, 64, 2, stride, &p1),
            Some(u64::from(base + stride))
        );
        assert_eq!(t.next_dst_offset(), u64::from(base + 2 * stride));

        // Verify job headers, payload words, and count.
        assert_eq!(memory[0], 2);
        assert_eq!(memory[4..8], [job(0, 2, 1), 64, base, payload_word(0, 4)]);
        assert_eq!(
            memory[8..12],
            [job(0, 2, 1), 64, base + stride, payload_word(4, 4)]
        );
        let pay_base = (PAYLOAD_BASE / 4) as usize;
        assert_eq!(&memory[pay_base..pay_base + 4], &p0);
        assert_eq!(&memory[pay_base + 4..pay_base + 8], &p1);

        // Interoperate cleanly with plain `place` jobs (32-byte slot, deduplicated).
        let plain_at = base + 2 * stride;
        assert_eq!(t.preview_plain_offset(9, 128, 10), Some(u64::from(plain_at)));
        assert_eq!(t.place(9, 128, 10), Some(u64::from(plain_at)));
        // Repeated plain record deduplicates to the same offset, and preview agrees.
        assert_eq!(t.preview_plain_offset(9, 128, 10), Some(u64::from(plain_at)));
        assert_eq!(t.place(9, 128, 10), Some(u64::from(plain_at)));
        assert_eq!(memory[0], 3);
        assert_eq!(memory[12..16], [job(1, 10, 2), 128, plain_at, 0]);

        // Respects payload_cap (8 dwords used, 8 left).
        assert!(t.can_place_multi(7, 0, 2, 8 * 4 + 12, 8));
        assert!(!t.can_place_multi(7, 0, 2, 9 * 4 + 12, 9));
        assert_eq!(t.place_multi(7, 0, 2, 9 * 4 + 12, &[1; 9]), None);
        // Invalid stride (< (payload + action) * 4 or unaligned) rejected.
        assert!(!t.can_place_multi(7, 0, 2, 4 * 4 + 8, 4));
        assert!(!t.can_place_multi(7, 0, 2, 4 * 4 + 14, 4));

        // Respects dst_cap (used = 2*28 + 32 = 88, 168 left).
        assert!(t.place_multi(7, 0, 2, 8 * 4 + 12, &[5; 8]).is_some()); // +44 -> 132 used, 16/16 payload
        assert_eq!(t.place_multi(7, 0, 2, 16, &[1]), None); // payload full
        // 0-payload multi-arg jobs still fit until dst_cap runs out.
        while t.can_place_multi(7, 0, 2, 32, 0) {
            assert!(t.place_multi(7, 0, 2, 32, &[]).is_some());
        }
        assert_eq!(t.place_multi(7, 0, 2, 32, &[]), None);
        // Canary untouched.
        assert_eq!(memory[TABLE_MULTI as usize / 4], 0xffff_ffff);
    }

    #[test]
    fn indirect_batch_sources_16() {
        assert_eq!(SOURCES, 16);
        let mut memory = vec![0u32; TABLE as usize / 4 + 1];
        let ids: [u64; SOURCES] = std::array::from_fn(|i| ((i + 1) * 10) as u64);
        // SAFETY: `memory` holds `TABLE` bytes and outlives `t`.
        let mut t = unsafe { Table::new(memory.as_mut_ptr().cast(), 0, JOBS * SLOT, 0, ids) };
        for (i, &id) in ids.iter().enumerate() {
            assert!(t.can_place(id, 0, 2), "source slot {i} must fit");
            assert_eq!(t.place(id, 0, 2), Some(i as u64 * u64::from(SLOT)));
            assert_eq!(memory[4 + 4 * i] & 15, i as u32);
            assert_eq!((memory[4 + 4 * i] >> 4) & 15, 2);
        }
        assert_eq!(t.remaining_jobs(), JOBS - SOURCES as u32);
        // A 17th unknown source ID cannot be placed.
        assert!(!t.can_place(170, 0, 2));
        assert_eq!(t.place(170, 0, 2), None);
    }
}
