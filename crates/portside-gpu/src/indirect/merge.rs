//! Indirect executions joined (`PORTSIDE_INDIRECT_MERGE`, default `2`: single +
//! multi-arg; `=1`: single-arg only; `=0`: off; `PORTSIDE_INDIRECT_MULTI=0`
//! disables multi-arg while keeping single-arg): an execution of one record
//! that comes right after another on the same host list is recorded with it,
//! as one `ExecuteIndirect` of more records, when:
//!
//! - no title call that records into the list came between them (a draw,
//!   a barrier, a copy, a target or viewport set);
//! - neither has a count buffer, and each asks for one record;
//! - the same kind and host pipeline;
//! - its record needed no clamp pass of its own (it was placed in an open
//!   batch, or found in a window clamped ahead);
//! - descriptor heaps did not change, IA vertex/index buffers did not change
//!   when the execution reads them (`DRAW`/`DRAW_INDEXED`), and any 1-view
//!   descriptor-table root SRVs/UAVs (`MultiPlan::tabled_views`) stayed
//!   identical;
//! - if root constants, descriptor tables, and root CBVs did not change: the
//!   run's last binding left `HostList::gpu_epoch` unsettled-free and nothing
//!   moved it since (`Verdict::Joins`, recorded via 1-arg `strided_sig`);
//! - if only root constants, descriptor tables, or root CBVs (or direct root
//!   SRVs/UAVs under `PORTSIDE_ROOT_SRV_DIRECT=1`) changed: both calls support
//!   multi-arg payloads and nothing moved `gpu_epoch` between them
//!   (`Verdict::JoinsMulti`, recorded via per-pipeline `multi_sig`);
//! - its record lies right after the run's last in the same scratch buffer,
//!   the run's step apart, with the same leading `payload_bytes`.
//!
//! The run's execution is held back ([`Held`]) until the list records
//! anything else: every title call that may record into the list, any
//! in-list barrier or copy (`HostList::note_gpu_barrier`), the list's close,
//! and the clamp passes and bindings of later executions record it first
//! ([`crate::host::HostList::flush_indirect`]).

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

/// Pure parser for `PORTSIDE_INDIRECT_MERGE` and `PORTSIDE_INDIRECT_MULTI`:
/// - `PORTSIDE_INDIRECT_MERGE=0` -> 0 (off)
/// - `PORTSIDE_INDIRECT_MERGE=1` -> 1 (single-arg only)
/// - `PORTSIDE_INDIRECT_MERGE=2` or unset -> 2 (single + multi-arg), unless
///   `PORTSIDE_INDIRECT_MULTI=0` clamps to 1
pub(crate) fn parse_mode(merge: Option<&str>, multi: Option<&str>) -> u8 {
    let base = match merge {
        Some("0") => 0,
        Some("1") => 1,
        _ => 2,
    };
    if base == 2 && multi == Some("0") {
        1
    } else {
        base
    }
}

/// Active indirect merge mode (`0` off, `1` single-arg only, `2` single + multi-arg).
#[inline]
pub(crate) fn mode() -> u8 {
    static MODE: AtomicU8 = AtomicU8::new(u8::MAX);
    let m = MODE.load(Ordering::Relaxed);
    if m != u8::MAX {
        m
    } else {
        init_mode(&MODE)
    }
}

#[cold]
#[inline(never)]
fn init_mode(cell: &AtomicU8) -> u8 {
    let m = parse_mode(
        std::env::var("PORTSIDE_INDIRECT_MERGE").ok().as_deref(),
        std::env::var("PORTSIDE_INDIRECT_MULTI").ok().as_deref(),
    );
    cell.store(m, Ordering::Relaxed);
    m
}

/// Whether single-arg indirect executions are joined (`mode() >= 1`).
#[inline]
pub(crate) fn on() -> bool {
    mode() >= 1
}

/// Whether multi-arg indirect executions are joined (`mode() >= 2`).
#[inline]
pub(crate) fn multi_on() -> bool {
    mode() >= 2
}

/// Per-category binding-change counters maintained by [`crate::draw::State`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Rebinds {
    /// Root constant changes: `[0]` graphics, `[1]` compute.
    pub(crate) constants: [u64; 2],
    /// Root descriptor table changes: `[0]` graphics, `[1]` compute.
    pub(crate) tables: [u64; 2],
    /// Root view (CBV/SRV/UAV) changes: `[0]` graphics, `[1]` compute.
    pub(crate) views: [u64; 2],
    /// Descriptor heap binding changes.
    pub(crate) heaps: u64,
    /// Vertex / index buffer binding changes.
    pub(crate) ia: u64,
}

/// Compact stack-resident root-argument payload for one multi-argument indirect
/// record (at most 64 dwords = D3D12 root-signature limit).
///
/// Backed by `[MaybeUninit<u32>; 64]` so `Default` performs zero stack
/// zeroing (eliminating ~256 B of memset per draw/indirect call) while
/// `words[..len]` is always strictly initialized.
#[derive(Clone, Copy)]
pub(crate) struct MultiPayload {
    words: [MaybeUninit<u32>; 64],
    len: u8,
}

impl Default for MultiPayload {
    #[inline]
    fn default() -> Self {
        Self {
            words: [const { MaybeUninit::uninit() }; 64],
            len: 0,
        }
    }
}

impl PartialEq for MultiPayload {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for MultiPayload {}

impl std::fmt::Debug for MultiPayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("MultiPayload").field(&self.as_slice()).finish()
    }
}

impl MultiPayload {
    /// Appends a slice of 32-bit dwords; returns `false` if it would exceed 64 dwords.
    #[inline]
    pub(crate) fn push_slice(&mut self, slice: &[u32]) -> bool {
        let idx = usize::from(self.len);
        let end = idx + slice.len();
        if end > 64 {
            return false;
        }
        // SAFETY: `idx + slice.len() <= 64`, `MaybeUninit<u32>` has the same
        // layout as `u32`, and `slice` does not overlap `self.words`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                slice.as_ptr(),
                self.words.as_mut_ptr().add(idx).cast::<u32>(),
                slice.len(),
            );
        }
        self.len = end as u8;
        true
    }

    /// Appends a 64-bit GPU virtual address as two little-endian 32-bit dwords.
    #[inline]
    pub(crate) fn push_u64(&mut self, value: u64) -> bool {
        let idx = usize::from(self.len);
        if idx + 2 > 64 {
            return false;
        }
        self.words[idx].write(value as u32);
        self.words[idx + 1].write((value >> 32) as u32);
        self.len = (idx + 2) as u8;
        true
    }

    /// Copies only the populated prefix (`0..other.len`) into `self`.
    #[inline]
    fn copy_from(&mut self, other: &Self) {
        let n = usize::from(other.len).min(64);
        self.len = n as u8;
        if n > 0 {
            // SAFETY: `other.words[..n]` is initialized and disjoint from `self.words`.
            unsafe {
                std::ptr::copy_nonoverlapping(other.words.as_ptr(), self.words.as_mut_ptr(), n);
            }
        }
    }

    /// Number of 32-bit dwords currently stored.
    #[inline]
    pub(crate) fn len(&self) -> u32 {
        u32::from(self.len)
    }

    /// The populated payload dwords.
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u32] {
        let n = usize::from(self.len).min(64);
        // SAFETY: `self.words[..n]` is initialized before `self.len` advances,
        // and `MaybeUninit<u32>` has identical layout and alignment to `u32`.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast::<u32>(), n) }
    }
}

/// Snapshot of title root-view addresses bound as 1-view descriptor tables
/// (`MultiPlan::tabled_views`); must remain identical across a merged run.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TabledViews {
    pub(crate) addrs: [u64; 8],
    pub(crate) len: u8,
    pub(crate) overflow: bool,
}

impl PartialEq for TabledViews {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.overflow == other.overflow && self.len == other.len && {
            let n = usize::from(self.len).min(self.addrs.len());
            self.addrs[..n] == other.addrs[..n]
        }
    }
}

impl Eq for TabledViews {}

impl TabledViews {
    #[inline]
    pub(crate) fn push(&mut self, addr: u64) {
        let idx = usize::from(self.len);
        if idx < self.addrs.len() {
            self.addrs[idx] = addr;
            self.len += 1;
        } else {
            self.overflow = true;
        }
    }
}

/// An indirect execution as the joining weighs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Call {
    /// The list's title calls before it ([`crate::host::HostList::title_calls`]).
    pub(crate) calls: u64,
    /// The title's changes of the binding before it ([`crate::draw::State::rebinds`]).
    pub(crate) rebinds: Rebinds,
    /// PC numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch.
    pub(crate) kind: u32,
    /// The host pipeline (its object's address).
    pub(crate) pipeline: usize,
    /// One record and no count buffer.
    pub(crate) single: bool,
    /// Kept alone whatever comes before or after it: structure builders,
    /// decoration bakes, `Role::Miss` ambient, and mesh dispatches under
    /// `PORTSIDE_MESH_TEST=scissor`.
    pub(crate) alone: bool,
    /// A clamp pass was recorded for its record (its own, a window's or a
    /// batch's that it opened).
    pub(crate) clamped: bool,
    /// Whether this call reads IA vertex/index buffers (`DRAW` or `DRAW_INDEXED`).
    pub(crate) uses_ia: bool,
    /// Whether this call's pipeline & slot support multi-argument root payloads.
    pub(crate) multi_capable: bool,
    /// Snapshot of 1-view descriptor-table root views (`MultiPlan::tabled_views`).
    pub(crate) tabled_views: TabledViews,
    /// `HostList::gpu_epoch()` before its binding.
    pub(crate) epoch: u64,
    /// The scratch buffer its record is in (the object's address), the
    /// record's offset there, the bytes from one record to the next there,
    /// and the leading root-argument payload bytes in each record.
    pub(crate) buffer: usize,
    pub(crate) at: u64,
    pub(crate) step: u32,
    pub(crate) payload_bytes: u32,
}

/// Executions recorded as one, or that could have been: the joining's
/// view of a list's last indirect executions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    pub(crate) kind: u32,
    pub(crate) pipeline: usize,
    pub(crate) single: bool,
    pub(crate) alone: bool,
    pub(crate) uses_ia: bool,
    pub(crate) multi_capable: bool,
    pub(crate) tabled_views: TabledViews,
    pub(crate) buffer: usize,
    /// The first record's offset, the step between records, the leading
    /// payload bytes in each record, and the record count.
    pub(crate) at: u64,
    pub(crate) step: u32,
    pub(crate) payload_bytes: u32,
    pub(crate) records: u32,
    /// The list's title calls, binding counters, and `gpu_epoch` after the last execution.
    pub(crate) calls: u64,
    pub(crate) rebinds: Rebinds,
    pub(crate) epoch: u64,
    /// The last execution's binding left `gpu_epoch` where it found it.
    pub(crate) settled: bool,
    /// True if any joined execution changed root arguments (requires `multi_sig`).
    pub(crate) varying_roots: bool,
    /// Root payload of the last record in this run (reused when a subsequent
    /// call joins with identical bindings).
    pub(crate) last_payload: MultiPayload,
}

impl Run {
    /// A run of `call` alone, which left the list's `gpu_epoch` at `gpu_epoch`.
    #[inline]
    pub(crate) fn of(call: &Call, gpu_epoch: u64, payload: MultiPayload) -> Run {
        Run {
            kind: call.kind,
            pipeline: call.pipeline,
            single: call.single,
            alone: call.alone,
            uses_ia: call.uses_ia,
            multi_capable: call.multi_capable,
            tabled_views: call.tabled_views,
            buffer: call.buffer,
            at: call.at,
            step: call.step,
            payload_bytes: call.payload_bytes,
            records: 1,
            calls: call.calls,
            rebinds: call.rebinds,
            epoch: gpu_epoch,
            settled: gpu_epoch == call.epoch,
            varying_roots: false,
            last_payload: payload,
        }
    }

    /// `call` joins this run as its last execution now; its preparation left
    /// `gpu_epoch` at `gpu_epoch`.
    #[inline]
    pub(crate) fn join(
        &mut self,
        call: &Call,
        gpu_epoch: u64,
        varied: bool,
        payload: MultiPayload,
    ) {
        self.records += 1;
        self.calls = call.calls;
        self.rebinds = call.rebinds;
        self.settled = gpu_epoch == call.epoch;
        self.epoch = gpu_epoch;
        self.varying_roots |= varied;
        self.last_payload.copy_from(&payload);
    }

    /// Where the next record of the run would be.
    #[inline]
    pub(crate) fn next(&self) -> u64 {
        self.at + u64::from(self.records) * u64::from(self.step)
    }
}

/// Whether an execution joins a list's run, and if not, why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Verdict {
    /// Identical bindings: joins via 1-arg `strided_sig`.
    Joins = 0,
    /// Varying root constants / tables / CBVs: joins via per-pipeline `multi_sig`.
    JoinsMulti = 1,
    /// The first indirect execution of the list (since its reset).
    First = 2,
    /// A title call that records into the list came between.
    Between = 3,
    /// It or the run has a count buffer or more than one record.
    Counted = 4,
    /// It or the run is kept alone ([`Call::alone`]).
    Alone = 5,
    /// Another kind of execution, or another pipeline.
    Differs = 6,
    /// A clamp pass was recorded for it.
    Clamped = 7,
    /// Descriptor heaps changed, or IA vertex/index buffers changed on a draw.
    ReboundHeapsOrIa = 8,
    /// A 1-view descriptor-table root SRV/UAV changed (or overflowed snapshot).
    ReboundTabledView = 9,
    /// Root args changed, but pipeline/slot cannot use multi-arg payloads.
    ReboundNotMulti = 10,
    /// The run's last binding moved `gpu_epoch`, or an in-list barrier ran.
    Unsettled = 11,
    /// Its record is not the one after the run's last in the same buffer,
    /// the run's step and payload size apart.
    Apart = 12,
}

/// Evaluates whether `call` can join `run`, and if not, the highest-priority reason.
#[inline]
pub(crate) fn verdict(run: Option<&Run>, call: &Call) -> Verdict {
    let Some(run) = run else {
        return Verdict::First;
    };
    if call.calls != run.calls {
        return Verdict::Between;
    }
    if !(call.single & run.single) {
        return Verdict::Counted;
    }
    if call.alone | run.alone {
        return Verdict::Alone;
    }
    if (call.kind != run.kind) | (call.pipeline != run.pipeline) {
        return Verdict::Differs;
    }
    if call.clamped {
        return Verdict::Clamped;
    }
    if call.rebinds.heaps != run.rebinds.heaps
        || ((call.uses_ia | run.uses_ia) && call.rebinds.ia != run.rebinds.ia)
    {
        return Verdict::ReboundHeapsOrIa;
    }
    let side = usize::from(call.kind == 2);
    let views_changed = call.rebinds.views[side] != run.rebinds.views[side];
    if views_changed
        && ((call.tabled_views.overflow | run.tabled_views.overflow)
            || call.tabled_views != run.tabled_views)
    {
        return Verdict::ReboundTabledView;
    }
    let roots_changed = (call.rebinds.constants[side] != run.rebinds.constants[side])
        | (call.rebinds.tables[side] != run.rebinds.tables[side])
        | views_changed;
    // Put the dominant `JoinsMulti` (~70% of indirect calls) path first.
    if roots_changed {
        if !(call.multi_capable & run.multi_capable) {
            return Verdict::ReboundNotMulti;
        }
        if call.epoch != run.epoch {
            return Verdict::Unsettled;
        }
        if call.at != run.next()
            || call.buffer != run.buffer
            || (call.step != run.step) | (call.payload_bytes != run.payload_bytes)
        {
            return Verdict::Apart;
        }
        Verdict::JoinsMulti
    } else {
        if !run.settled || call.epoch != run.epoch {
            return Verdict::Unsettled;
        }
        if call.at != run.next()
            || call.buffer != run.buffer
            || (call.step != run.step) | (call.payload_bytes != run.payload_bytes)
        {
            return Verdict::Apart;
        }
        Verdict::Joins
    }
}

/// A run's execution not recorded yet: single-record, strided 1-arg, and
/// per-pipeline multi-arg command signatures plus the scratch buffer it reads.
pub(crate) struct Held {
    pub(crate) single_sig: ID3D12CommandSignature,
    pub(crate) strided_sig: Option<ID3D12CommandSignature>,
    pub(crate) multi_sig: Option<ID3D12CommandSignature>,
    pub(crate) buffer: ID3D12Resource,
}

impl Held {
    /// Records the execution of `run` using the zero-overhead signature for its
    /// actual record count and root variance.
    #[inline]
    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList, run: &Run) {
        let (sig, offset) = if run.records > 1 {
            if run.varying_roots {
                (
                    self.multi_sig
                        .as_ref()
                        .expect("multi_sig set for varying run"),
                    run.at,
                )
            } else {
                (
                    self.strided_sig
                        .as_ref()
                        .expect("strided_sig set for joined run"),
                    run.at + u64::from(run.payload_bytes),
                )
            }
        } else {
            (&self.single_sig, run.at + u64::from(run.payload_bytes))
        };
        // SAFETY: open list with run's PSO/root/heaps/targets/non-varying roots bound;
        // `buffer` is in `INDIRECT_ARGUMENT`; `sig` is cached for the process.
        unsafe { list.ExecuteIndirect(sig, run.records, &self.buffer, offset, None, 0) };
    }
}

/// Maximum number of concurrent PSO buckets held for barrier-free consecutive
/// indirect `DISPATCH` or reorder-safe `MESH` executions.
#[allow(dead_code)]
pub(crate) const MAX_BUCKETS: usize = 8;

/// PC indirect argument kind for compute `Dispatch` (`D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH`).
#[allow(dead_code)]
pub(crate) const KIND_DISPATCH: u8 = 2;

/// PC indirect argument kind for mesh `DispatchMesh` (`D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH`).
#[allow(dead_code)]
pub(crate) const KIND_MESH: u8 = 10;

/// Maximum non-varying static root bindings preserved per bucket or direct
/// dispatch run (`SLOT_STRIDES`, `SLOT_TABLE_STRIDES`, `SLOT_FAULTS`, and
/// bounded 1-view `tabled_views` descriptor tables).
#[allow(dead_code)]
pub(crate) const MAX_STATIC_ROOTS: usize = 8;

/// Maximum consecutive direct compute dispatches accumulated in one
/// [`DirectDispatchRun`] before splitting into another zero-clamp
/// `ExecuteIndirect`.
#[allow(dead_code)]
pub(crate) const DIRECT_DISPATCH_CAP: u32 = 256;

/// Kind of non-varying root parameter bound once before executing an
/// [`IndirectBucket`] or [`DirectDispatchRun`] during `HostList::flush_indirect`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StaticRootKind {
    /// `Set{Compute,Graphics}RootShaderResourceView(param, gpu_addr)`
    /// (e.g. `SLOT_STRIDES`, `SLOT_TABLE_STRIDES`).
    Srv,
    /// `Set{Compute,Graphics}RootUnorderedAccessView(param, gpu_addr)`
    /// (e.g. `SLOT_FAULTS`).
    Uav,
    /// `Set{Compute,Graphics}RootConstantBufferView(param, gpu_addr)`.
    Cbv,
    /// `Set{Compute,Graphics}RootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_addr })`
    /// (e.g. 1-view bounded `tabled_views` tables).
    DescriptorTable,
}

/// One non-varying root binding captured for self-contained replay during
/// `HostList::flush_indirect` without calling back into `draw::State`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StaticRoot {
    pub(crate) param: u32,
    pub(crate) kind: StaticRootKind,
    /// 64-bit GPU virtual address or `D3D12_GPU_DESCRIPTOR_HANDLE.ptr`.
    pub(crate) gpu_addr: u64,
}

/// Compact fixed-capacity list of [`StaticRoot`] bindings (`<= MAX_STATIC_ROOTS`).
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(crate) struct StaticRoots {
    pub(crate) entries: [StaticRoot; MAX_STATIC_ROOTS],
    pub(crate) len: u8,
}

impl Default for StaticRoots {
    #[inline]
    fn default() -> Self {
        const EMPTY: StaticRoot = StaticRoot {
            param: 0,
            kind: StaticRootKind::Srv,
            gpu_addr: 0,
        };
        Self {
            entries: [EMPTY; MAX_STATIC_ROOTS],
            len: 0,
        }
    }
}

impl PartialEq for StaticRoots {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for StaticRoots {}

impl std::fmt::Debug for StaticRoots {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("StaticRoots").field(&self.as_slice()).finish()
    }
}

#[allow(dead_code)]
impl StaticRoots {
    /// Appends a static root binding; returns `false` if already at [`MAX_STATIC_ROOTS`].
    #[inline]
    pub(crate) fn push(&mut self, root: StaticRoot) -> bool {
        let idx = usize::from(self.len);
        if idx >= MAX_STATIC_ROOTS {
            return false;
        }
        self.entries[idx] = root;
        self.len = (idx + 1) as u8;
        true
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        usize::from(self.len).min(MAX_STATIC_ROOTS)
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[StaticRoot] {
        &self.entries[..self.len()]
    }

    /// Replays all captured static roots onto `list` for compute (`true`) or
    /// graphics (`false`) execution.
    #[inline]
    pub(crate) fn bind(&self, list: &ID3D12GraphicsCommandList, compute: bool) {
        for r in self.as_slice() {
            // SAFETY: open command list with matching root signature bound;
            // GPU VAs and descriptor handles remain live through submission.
            unsafe {
                match (compute, r.kind) {
                    (true, StaticRootKind::Srv) => {
                        list.SetComputeRootShaderResourceView(r.param, r.gpu_addr);
                    }
                    (false, StaticRootKind::Srv) => {
                        list.SetGraphicsRootShaderResourceView(r.param, r.gpu_addr);
                    }
                    (true, StaticRootKind::Uav) => {
                        list.SetComputeRootUnorderedAccessView(r.param, r.gpu_addr);
                    }
                    (false, StaticRootKind::Uav) => {
                        list.SetGraphicsRootUnorderedAccessView(r.param, r.gpu_addr);
                    }
                    (true, StaticRootKind::Cbv) => {
                        list.SetComputeRootConstantBufferView(r.param, r.gpu_addr);
                    }
                    (false, StaticRootKind::Cbv) => {
                        list.SetGraphicsRootConstantBufferView(r.param, r.gpu_addr);
                    }
                    (true, StaticRootKind::DescriptorTable) => {
                        list.SetComputeRootDescriptorTable(
                            r.param,
                            D3D12_GPU_DESCRIPTOR_HANDLE { ptr: r.gpu_addr },
                        );
                    }
                    (false, StaticRootKind::DescriptorTable) => {
                        list.SetGraphicsRootDescriptorTable(
                            r.param,
                            D3D12_GPU_DESCRIPTOR_HANDLE { ptr: r.gpu_addr },
                        );
                    }
                }
            }
        }
    }
}

/// One staged indirect execution queued inside an [`IndirectBucket`] until
/// FIFO drain places every item of the bucket contiguously into `batch::Table`
/// and emits a single multi-arg `ExecuteIndirect`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StagedCall {
    /// Host shadow buffer ID ([`crate::shadow::Shadow::id`]).
    pub(crate) source_id: u64,
    /// Byte offset of the indirect argument record within the source buffer.
    pub(crate) source_offset: u64,
    /// Packed inline root-argument payload (`payload_dwords` words).
    pub(crate) payload: MultiPayload,
}

/// Remaining capacity inside the active [`super::batch::Table`] against which
/// [`IndirectBuckets`] accounts for staged reservations so FIFO flush never
/// overflows the open batch.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BatchHeadroom {
    pub(crate) jobs: u32,
    pub(crate) dst_bytes: u32,
    pub(crate) payload_dwords: u32,
}

#[allow(dead_code)]
impl BatchHeadroom {
    /// Full capacity of a fresh multi-arg `batch::Table` (`batch::JOBS`,
    /// `batch::DST_BYTES_MULTI - batch::DST_TAIL_SLACK`, and
    /// `(batch::TABLE_MULTI - batch::PAYLOAD_BASE) / 4`).
    #[inline]
    pub(crate) const fn full_multi() -> Self {
        const MAX_PAYLOAD_DWORDS: u32 =
            ((super::batch::TABLE_MULTI as u32) - super::batch::PAYLOAD_BASE) / 4;
        Self {
            jobs: super::batch::JOBS,
            dst_bytes: super::batch::DST_BYTES_MULTI - super::batch::DST_TAIL_SLACK,
            payload_dwords: MAX_PAYLOAD_DWORDS,
        }
    }

    /// Remaining capacity queried directly from an open [`super::batch::Table`].
    #[inline]
    pub(crate) fn from_table(table: &super::batch::Table) -> Self {
        Self {
            jobs: table.remaining_jobs(),
            dst_bytes: table.remaining_dst_bytes(),
            payload_dwords: table.remaining_payload_dwords(),
        }
    }
}

/// Self-contained PSO bucket drained in FIFO order by `HostList::flush_indirect`
/// without calling back into `draw::State`.
#[allow(dead_code)]
#[derive(Clone)]
pub(crate) struct IndirectBucket {
    pub(crate) pipeline_key: usize,
    /// PC indirect argument kind (`KIND_DISPATCH = 2` or `KIND_MESH = 10`).
    pub(crate) kind: u8,
    pub(crate) pso: Option<ID3D12PipelineState>,
    pub(crate) root: Option<ID3D12RootSignature>,
    pub(crate) multi_sig: Option<ID3D12CommandSignature>,
    /// Tight byte stride of each multi-arg record in the batch scratch buffer.
    pub(crate) stride: u32,
    /// Fixed inline payload dword count expected by `multi_sig`.
    pub(crate) payload_dwords: u32,
    /// Non-varying roots (`SLOT_STRIDES`, `SLOT_TABLE_STRIDES`, `SLOT_FAULTS`,
    /// bounded `tabled_views` descriptor tables) bound once before execution.
    pub(crate) static_roots: StaticRoots,
    /// Staged indirect calls belonging to this pipeline in arrival order.
    pub(crate) items: Vec<StagedCall>,
}

// SAFETY: D3D12 PSO, root signature, and command signature COM objects are free-threaded.
unsafe impl Send for IndirectBucket {}
// SAFETY: as above.
unsafe impl Sync for IndirectBucket {}

impl std::fmt::Debug for IndirectBucket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IndirectBucket")
            .field("pipeline_key", &self.pipeline_key)
            .field("kind", &self.kind)
            .field("stride", &self.stride)
            .field("payload_dwords", &self.payload_dwords)
            .field("static_roots", &self.static_roots)
            .field("items", &self.items.len())
            .finish()
    }
}

#[allow(dead_code)]
impl IndirectBucket {
    /// Binds this bucket's pipeline state, root signature, and static roots
    /// onto `list` for self-contained replay inside `HostList::flush_indirect`.
    /// Returns `false` if COM handles are absent.
    #[inline]
    pub(crate) fn bind_for_flush(&self, list: &ID3D12GraphicsCommandList) -> bool {
        let (Some(pso), Some(root)) = (&self.pso, &self.root) else {
            return false;
        };
        let compute = self.kind == KIND_DISPATCH;
        // SAFETY: open command list; PSO and root signature stay alive in `self`.
        unsafe {
            list.SetPipelineState(pso);
            if compute {
                list.SetComputeRootSignature(root);
            } else {
                list.SetGraphicsRootSignature(root);
            }
        }
        self.static_roots.bind(list, compute);
        true
    }
}

/// Pipeline, root-signature, and burst-compatibility metadata for an incoming
/// indirect call offered to [`IndirectBuckets::push_or_flush`].
#[allow(dead_code)]
#[derive(Clone)]
pub(crate) struct BucketMeta {
    pub(crate) pipeline_key: usize,
    /// PC indirect argument kind (`KIND_DISPATCH = 2` or `KIND_MESH = 10`).
    pub(crate) kind: u8,
    /// True if reordering this call across barrier-free peers in the same
    /// burst is valid (always true for barrier-free compute; true for
    /// depth-only / reorder-safe mesh passes).
    pub(crate) reorder_safe: bool,
    pub(crate) pso: Option<ID3D12PipelineState>,
    pub(crate) root: Option<ID3D12RootSignature>,
    pub(crate) multi_sig: Option<ID3D12CommandSignature>,
    pub(crate) stride: u32,
    pub(crate) payload_dwords: u32,
    pub(crate) static_roots: StaticRoots,
    pub(crate) tabled_views: TabledViews,
    pub(crate) calls: u64,
    pub(crate) epoch: u64,
    pub(crate) heaps: u64,
}

// SAFETY: D3D12 PSO, root signature, and command signature COM objects are free-threaded.
unsafe impl Send for BucketMeta {}
// SAFETY: as above.
unsafe impl Sync for BucketMeta {}

/// Why [`IndirectBuckets::push_or_flush`] could not stage the incoming call
/// into the active burst without draining first.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BucketFlushReason {
    /// Unsupported kind (e.g. `DRAW` / `DRAW_INDEXED`), not reorder-safe,
    /// overflowed `tabled_views`, or malformed stride / payload width.
    UnsupportedOrUnsafe,
    /// Burst compatibility broke (`kind`, `calls`, `epoch`, `heaps`, or `tabled_views`).
    BurstChanged,
    /// Matching pipeline bucket had a differing stride, payload width, or static roots.
    BucketMismatch,
    /// Already holding [`MAX_BUCKETS`] distinct pipelines and incoming PSO is new.
    BucketCapReached,
    /// Staging this call would exceed remaining `batch::Table` headroom
    /// (`JOBS`, `DST_BYTES_MULTI`, or `(TABLE_MULTI - PAYLOAD_BASE) / 4`).
    HeadroomExceeded,
}

/// Outcome returned by [`IndirectBuckets::push_or_flush`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PushOutcome {
    /// Appended `item` to existing bucket `bucket` (now holding `items` calls).
    Appended { bucket: usize, items: usize },
    /// Opened a new concurrent bucket `bucket` in the active burst.
    Opened { bucket: usize },
    /// Caller must drain all active buckets via [`IndirectBuckets::drain_fifo`]
    /// before handling this incoming call (the incoming call was NOT staged).
    FlushFirst(BucketFlushReason),
}

#[allow(dead_code)]
#[inline]
fn is_bucketable_kind(kind: u8) -> bool {
    matches!(kind, KIND_DISPATCH | KIND_MESH)
}

/// Holds up to [`MAX_BUCKETS`] active PSO buckets for barrier-free consecutive
/// indirect `DISPATCH` (`kind == 2`) OR reorder-safe `MESH` (`kind == 10`)
/// bursts.
///
/// Reordering barrier-free calls of the same burst (`A0, B0, A1, B1` ->
/// FIFO `[A0, A1], [B0, B1]`) lets `HostList::flush_indirect` place every item
/// of each bucket contiguously into the open `batch::Table` and issue ONE
/// multi-arg `ExecuteIndirect` per distinct pipeline. Tracks both burst
/// compatibility `(kind, calls, epoch, heaps, tabled_views)` and batch-table
/// headroom `(reserved_jobs, reserved_dst_bytes, reserved_payload_dwords)` so
/// callers flush cleanly before overflowing `batch::Table`.
#[allow(dead_code)]
#[derive(Clone, Debug, Default)]
pub(crate) struct IndirectBuckets {
    /// Cache-line-resident PSO keys mirroring `buckets[i].pipeline_key` so
    /// bucket lookup scans 1 cache line (64 B).
    pipelines: [usize; MAX_BUCKETS],
    buckets: Vec<IndirectBucket>,
    kind: u8,
    calls: u64,
    epoch: u64,
    heaps: u64,
    tabled_views: TabledViews,
    reserved_jobs: u32,
    reserved_dst_bytes: u32,
    reserved_payload_dwords: u32,
}

#[allow(dead_code)]
impl IndirectBuckets {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.buckets.len()
    }

    #[inline]
    pub(crate) fn buckets(&self) -> &[IndirectBucket] {
        &self.buckets
    }

    #[inline]
    pub(crate) fn kind(&self) -> u8 {
        self.kind
    }

    #[inline]
    pub(crate) fn reserved_jobs(&self) -> u32 {
        self.reserved_jobs
    }

    #[inline]
    pub(crate) fn reserved_dst_bytes(&self) -> u32 {
        self.reserved_dst_bytes
    }

    #[inline]
    pub(crate) fn reserved_payload_dwords(&self) -> u32 {
        self.reserved_payload_dwords
    }

    #[inline]
    pub(crate) fn total_items(&self) -> usize {
        self.reserved_jobs as usize
    }

    /// Whether staging one additional call of `(stride, payload_dwords)` fits
    /// within the active `batch::Table`'s remaining `headroom`.
    #[inline]
    pub(crate) fn has_headroom(
        &self,
        headroom: BatchHeadroom,
        stride: u32,
        payload_dwords: u32,
    ) -> bool {
        self.reserved_jobs
            .checked_add(1)
            .is_some_and(|j| j <= headroom.jobs)
            && self
                .reserved_dst_bytes
                .checked_add(stride)
                .is_some_and(|d| d <= headroom.dst_bytes)
            && self
                .reserved_payload_dwords
                .checked_add(payload_dwords)
                .is_some_and(|p| p <= headroom.payload_dwords)
    }

    #[inline]
    fn find_bucket(&self, pipeline_key: usize) -> Option<usize> {
        let len = self.buckets.len();
        let inline = len.min(MAX_BUCKETS);
        if let Some(i) = self.pipelines[..inline]
            .iter()
            .position(|&p| p == pipeline_key)
        {
            return Some(i);
        }
        if len > MAX_BUCKETS {
            return self.buckets[MAX_BUCKETS..]
                .iter()
                .position(|b| b.pipeline_key == pipeline_key)
                .map(|i| i + MAX_BUCKETS);
        }
        None
    }

    #[inline]
    fn reset_burst_state(&mut self) {
        self.kind = 0;
        self.calls = 0;
        self.epoch = 0;
        self.heaps = 0;
        self.tabled_views = TabledViews::default();
        self.reserved_jobs = 0;
        self.reserved_dst_bytes = 0;
        self.reserved_payload_dwords = 0;
    }

    /// Attempts to stage `item` under `meta` into the active burst (either
    /// appending to a matching pipeline bucket or opening a new bucket up to
    /// [`MAX_BUCKETS`]). Returns [`PushOutcome::FlushFirst`] without mutating
    /// `self` when burst compatibility, bucket capacity, or `batch::Table`
    /// headroom requires draining existing buckets first.
    #[inline]
    pub(crate) fn push_or_flush(
        &mut self,
        meta: &BucketMeta,
        item: StagedCall,
        headroom: BatchHeadroom,
    ) -> PushOutcome {
        // Both DISPATCH (2) and MESH (10) have 12-byte (3-dword) action args.
        const ACTION_DWORDS: u32 = 3;
        if !is_bucketable_kind(meta.kind)
            || !meta.reorder_safe
            || meta.tabled_views.overflow
            || item.payload.len() != meta.payload_dwords
            || !meta.stride.is_multiple_of(4)
            || meta.payload_dwords > 64
            || meta.stride < (meta.payload_dwords + ACTION_DWORDS) * 4
        {
            return PushOutcome::FlushFirst(BucketFlushReason::UnsupportedOrUnsafe);
        }

        if !self.buckets.is_empty()
            && (meta.kind != self.kind
                || meta.calls != self.calls
                || meta.epoch != self.epoch
                || meta.heaps != self.heaps
                || meta.tabled_views != self.tabled_views)
        {
            return PushOutcome::FlushFirst(BucketFlushReason::BurstChanged);
        }

        if !self.has_headroom(headroom, meta.stride, meta.payload_dwords) {
            return PushOutcome::FlushFirst(BucketFlushReason::HeadroomExceeded);
        }

        if let Some(idx) = self.find_bucket(meta.pipeline_key) {
            let bucket = &mut self.buckets[idx];
            if bucket.stride != meta.stride
                || bucket.payload_dwords != meta.payload_dwords
                || bucket.static_roots != meta.static_roots
            {
                return PushOutcome::FlushFirst(BucketFlushReason::BucketMismatch);
            }
            bucket.items.push(item);
            let items = bucket.items.len();
            self.reserved_jobs += 1;
            self.reserved_dst_bytes += meta.stride;
            self.reserved_payload_dwords += meta.payload_dwords;
            return PushOutcome::Appended { bucket: idx, items };
        }

        if self.buckets.len() >= MAX_BUCKETS {
            return PushOutcome::FlushFirst(BucketFlushReason::BucketCapReached);
        }

        if self.buckets.is_empty() {
            self.kind = meta.kind;
            self.calls = meta.calls;
            self.epoch = meta.epoch;
            self.heaps = meta.heaps;
            self.tabled_views = meta.tabled_views;
        }

        let idx = self.buckets.len();
        self.pipelines[idx] = meta.pipeline_key;
        self.buckets.push(IndirectBucket {
            pipeline_key: meta.pipeline_key,
            kind: meta.kind,
            pso: meta.pso.clone(),
            root: meta.root.clone(),
            multi_sig: meta.multi_sig.clone(),
            stride: meta.stride,
            payload_dwords: meta.payload_dwords,
            static_roots: meta.static_roots,
            items: vec![item],
        });
        self.reserved_jobs += 1;
        self.reserved_dst_bytes += meta.stride;
        self.reserved_payload_dwords += meta.payload_dwords;
        PushOutcome::Opened { bucket: idx }
    }

    /// Zero-reallocation FIFO draining iterator over all staged buckets in
    /// insertion order, resetting burst/headroom counters while retaining
    /// internal `Vec` capacity.
    #[inline]
    pub(crate) fn drain_fifo(&mut self) -> std::vec::Drain<'_, IndirectBucket> {
        self.reset_burst_state();
        self.buckets.drain(..)
    }

    /// Moves all staged buckets into `out` in FIFO insertion order while
    /// retaining `self`'s backing capacity.
    #[inline]
    pub(crate) fn drain_fifo_into(&mut self, out: &mut Vec<IndirectBucket>) {
        self.reset_burst_state();
        out.extend(self.buckets.drain(..));
    }

    /// Drops all staged buckets and resets counters without releasing capacity.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.reset_burst_state();
        self.buckets.clear();
    }
}

/// Metadata describing an incoming direct compute `Dispatch(x, y, z)` offered
/// to [`DirectDispatchRun::push_or_flush`].
#[allow(dead_code)]
#[derive(Clone)]
pub(crate) struct DirectDispatchMeta {
    pub(crate) pipeline_key: usize,
    pub(crate) pso: Option<ID3D12PipelineState>,
    pub(crate) root: Option<ID3D12RootSignature>,
    pub(crate) multi_sig: Option<ID3D12CommandSignature>,
    /// Dwords per record (`payload_dwords + 3`, trailing 3 dwords = `[x, y, z]`).
    pub(crate) stride_dwords: u32,
    pub(crate) static_roots: StaticRoots,
    pub(crate) calls: u64,
    pub(crate) epoch: u64,
    pub(crate) heaps: u64,
    pub(crate) tabled_views: TabledViews,
}

// SAFETY: D3D12 PSO, root signature, and command signature COM objects are free-threaded.
unsafe impl Send for DirectDispatchMeta {}
// SAFETY: as above.
unsafe impl Sync for DirectDispatchMeta {}

/// Why [`DirectDispatchRun::push_or_flush`] requires flushing the active run
/// before accepting the incoming direct dispatch.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirectFlushReason {
    /// Invalid stride (`stride_dwords != payload.len() + 3`) or overflowed `tabled_views`.
    Invalid,
    /// Pipeline, stride, static roots, or burst context (`calls`, `epoch`, `heaps`, `tabled_views`) changed.
    Incompatible,
    /// Reached [`DIRECT_DISPATCH_CAP`] (256) records; split into a new run.
    CapReached,
}

/// Outcome returned by [`DirectDispatchRun::push_or_flush`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirectPushOutcome {
    /// Opened a new direct-dispatch run (`count == 1`).
    Started,
    /// Appended to the active run (new `count` in `2..=DIRECT_DISPATCH_CAP`).
    Appended(u32),
    /// Caller must flush the active run first (incoming dispatch was NOT appended).
    FlushFirst(DirectFlushReason),
}

/// Execution mode for draining a [`DirectDispatchRun`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DirectFlushKind {
    /// No dispatches buffered.
    Empty,
    /// Single buffered dispatch: emit normal `list.Dispatch(x, y, z)` (zero upload / indirect overhead).
    Single([u32; 3]),
    /// `2..=DIRECT_DISPATCH_CAP` consecutive identical-PSO dispatches: copy
    /// `dwords()` (`byte_len` bytes) into linear upload memory and emit ONE
    /// zero-clamp `ExecuteIndirect(multi_sig, count, &upload_buf, offset, None, 0)`.
    Multi {
        count: u32,
        stride_bytes: u32,
        byte_len: u64,
    },
}

/// Accumulates consecutive barrier-free identical-PSO direct compute dispatches
/// (capped at [`DIRECT_DISPATCH_CAP`] = 256 records) so `draw.rs::dispatch` can
/// flush `count == 1` as a normal `Dispatch` and `count >= 2` as ONE zero-clamp
/// multi-arg `ExecuteIndirect` straight from upload memory.
#[allow(dead_code)]
#[derive(Clone, Default)]
pub(crate) struct DirectDispatchRun {
    pub(crate) pipeline_key: usize,
    pub(crate) pso: Option<ID3D12PipelineState>,
    pub(crate) root: Option<ID3D12RootSignature>,
    pub(crate) multi_sig: Option<ID3D12CommandSignature>,
    pub(crate) stride_dwords: u32,
    pub(crate) static_roots: StaticRoots,
    pub(crate) calls: u64,
    pub(crate) epoch: u64,
    pub(crate) heaps: u64,
    pub(crate) tabled_views: TabledViews,
    /// Tightly packed stream of `count * stride_dwords` words (`[payload..., x, y, z]` per record).
    pub(crate) dwords: Vec<u32>,
    pub(crate) count: u32,
}

// SAFETY: D3D12 PSO, root signature, and command signature COM objects are free-threaded.
unsafe impl Send for DirectDispatchRun {}
// SAFETY: as above.
unsafe impl Sync for DirectDispatchRun {}

impl std::fmt::Debug for DirectDispatchRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectDispatchRun")
            .field("pipeline_key", &self.pipeline_key)
            .field("stride_dwords", &self.stride_dwords)
            .field("count", &self.count)
            .field("epoch", &self.epoch)
            .field("heaps", &self.heaps)
            .finish()
    }
}

#[allow(dead_code)]
impl DirectDispatchRun {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    #[inline]
    pub(crate) fn stride_dwords(&self) -> u32 {
        self.stride_dwords
    }

    #[inline]
    pub(crate) fn stride_bytes(&self) -> u32 {
        self.stride_dwords * 4
    }

    #[inline]
    pub(crate) fn byte_len(&self) -> u64 {
        (self.dwords.len() as u64) * 4
    }

    #[inline]
    pub(crate) fn dwords(&self) -> &[u32] {
        &self.dwords
    }

    /// Trailing `[x, y, z]` group counts when `count == 1`.
    #[inline]
    pub(crate) fn single_groups(&self) -> Option<[u32; 3]> {
        if self.count != 1 || self.stride_dwords < 3 {
            return None;
        }
        let n = self.dwords.len();
        if n != self.stride_dwords as usize {
            return None;
        }
        Some([self.dwords[n - 3], self.dwords[n - 2], self.dwords[n - 1]])
    }

    /// Leading root-argument payload dwords when `count == 1`.
    #[inline]
    pub(crate) fn single_payload(&self) -> Option<&[u32]> {
        if self.count != 1 || self.stride_dwords < 3 {
            return None;
        }
        let n = self.dwords.len();
        if n != self.stride_dwords as usize {
            return None;
        }
        Some(&self.dwords[..n - 3])
    }

    /// Classifies how callers should emit this run (`Empty`, `Single([x,y,z])`,
    /// or `Multi` zero-clamp `ExecuteIndirect`).
    #[inline]
    pub(crate) fn flush_kind(&self) -> DirectFlushKind {
        match self.count {
            0 => DirectFlushKind::Empty,
            1 => self
                .single_groups()
                .map_or(DirectFlushKind::Empty, DirectFlushKind::Single),
            count => DirectFlushKind::Multi {
                count,
                stride_bytes: self.stride_bytes(),
                byte_len: self.byte_len(),
            },
        }
    }

    /// Checks whether an incoming direct dispatch with `meta` and `payload_dwords`
    /// can be appended without flushing first.
    #[inline]
    pub(crate) fn can_append(
        &self,
        meta: &DirectDispatchMeta,
        payload_dwords: u32,
    ) -> Result<(), DirectFlushReason> {
        if meta.tabled_views.overflow
            || payload_dwords > 64
            || meta.stride_dwords != payload_dwords + 3
        {
            return Err(DirectFlushReason::Invalid);
        }
        if self.count == 0 {
            return Ok(());
        }
        if self.count >= DIRECT_DISPATCH_CAP {
            return Err(DirectFlushReason::CapReached);
        }
        if self.pipeline_key != meta.pipeline_key
            || self.stride_dwords != meta.stride_dwords
            || self.calls != meta.calls
            || self.epoch != meta.epoch
            || self.heaps != meta.heaps
            || self.tabled_views != meta.tabled_views
            || self.static_roots != meta.static_roots
        {
            return Err(DirectFlushReason::Incompatible);
        }
        Ok(())
    }

    /// Attempts to start or append a direct compute dispatch `(payload, groups)`.
    /// On [`DirectPushOutcome::FlushFirst`], `self` is left untouched so the
    /// caller can flush, call [`Self::clear`], and re-push.
    #[inline]
    pub(crate) fn push_or_flush(
        &mut self,
        meta: &DirectDispatchMeta,
        payload: &MultiPayload,
        groups: [u32; 3],
    ) -> DirectPushOutcome {
        if let Err(reason) = self.can_append(meta, payload.len()) {
            return DirectPushOutcome::FlushFirst(reason);
        }
        let started = self.count == 0;
        if started {
            self.pipeline_key = meta.pipeline_key;
            self.pso = meta.pso.clone();
            self.root = meta.root.clone();
            self.multi_sig = meta.multi_sig.clone();
            self.stride_dwords = meta.stride_dwords;
            self.static_roots = meta.static_roots;
            self.calls = meta.calls;
            self.epoch = meta.epoch;
            self.heaps = meta.heaps;
            self.tabled_views = meta.tabled_views;
            self.dwords.clear();
        }
        self.dwords.extend_from_slice(payload.as_slice());
        self.dwords.extend_from_slice(&groups);
        self.count += 1;
        if started {
            DirectPushOutcome::Started
        } else {
            DirectPushOutcome::Appended(self.count)
        }
    }

    /// Binds this run's compute PSO, root signature, and static roots onto
    /// `list` for self-contained replay during flush.
    #[inline]
    pub(crate) fn bind_for_flush(&self, list: &ID3D12GraphicsCommandList) -> bool {
        let (Some(pso), Some(root)) = (&self.pso, &self.root) else {
            return false;
        };
        // SAFETY: open command list; live PSO and compute root signature.
        unsafe {
            list.SetPipelineState(pso);
            list.SetComputeRootSignature(root);
        }
        self.static_roots.bind(list, true);
        true
    }

    /// Resets the active run while retaining `self.dwords` backing capacity for
    /// zero-allocation steady-state batching.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.pipeline_key = 0;
        self.pso = None;
        self.root = None;
        self.multi_sig = None;
        self.stride_dwords = 0;
        self.static_roots = StaticRoots::default();
        self.calls = 0;
        self.epoch = 0;
        self.heaps = 0;
        self.tabled_views = TabledViews::default();
        self.dwords.clear();
        self.count = 0;
    }
}

/// Cache-line-isolated per-worker counter shard: eliminates MESI cache-line
/// bouncing across the 14 concurrent `PORTSIDE_THIN` translation threads when
/// `count()` runs ~4,450 times per frame.
#[repr(align(64))]
struct CounterShard([AtomicU64; 15]);

impl CounterShard {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; 15])
    }
}

const SHARD_COUNT: usize = 32;
static SHARDS: [CounterShard; SHARD_COUNT] = [const { CounterShard::new() }; SHARD_COUNT];
static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static SHARD_IDX: usize = NEXT_SHARD.fetch_add(1, Ordering::Relaxed) & (SHARD_COUNT - 1);
}

const JOINED_SAME: usize = 13;
const JOINED_MULTI: usize = 14;

#[inline]
fn count_in(shard: &CounterShard, verdict: Verdict, joined: bool, multi: bool) {
    let counters = &shard.0;
    if joined {
        if multi && verdict == Verdict::JoinsMulti {
            counters[JOINED_MULTI].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if !multi && verdict == Verdict::Joins {
            counters[JOINED_SAME].fetch_add(1, Ordering::Relaxed);
            return;
        }
        counters[verdict as usize].fetch_add(1, Ordering::Relaxed);
        counters[if multi { JOINED_MULTI } else { JOINED_SAME }].fetch_add(1, Ordering::Relaxed);
    } else {
        counters[verdict as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// Records one indirect execution with `verdict`; `joined` if merged into the
/// prior run, `multi` if merged via varying multi-arg roots.
///
/// Uses a single relaxed atomic increment on a thread-dedicated 64-byte-aligned
/// shard for the hot `joined-same` and `joined-multi` cases (avoiding both
/// cross-core cache-line bouncing and double RMWs).
#[inline]
pub(crate) fn count(verdict: Verdict, joined: bool, multi: bool) {
    let idx = SHARD_IDX.with(|&i| i);
    count_in(&SHARDS[idx], verdict, joined, multi);
}

/// Drains and aggregates `shards`, reconstructing full `joins`
/// (`unjoined + joined_same`) and `joins_multi` (`unjoined + joined_multi`)
/// candidate totals.
fn drain_shards(shards: &[CounterShard]) -> [u64; 15] {
    let mut totals = [0u64; 15];
    for shard in shards {
        for (dst, src) in totals.iter_mut().zip(&shard.0) {
            *dst += src.swap(0, Ordering::Relaxed);
        }
    }
    totals[Verdict::Joins as usize] += totals[JOINED_SAME];
    totals[Verdict::JoinsMulti as usize] += totals[JOINED_MULTI];
    totals
}

/// The frame line of the joining: per frame of the last `frames`.
pub(crate) fn line(frames: f64) {
    let totals = drain_shards(&SHARDS);
    // The clamp passes (`crate::indirect::note_pass`), per frame.
    let passes = crate::indirect::take_passes().map(|n| n as f64 / frames);
    let [
        joins,
        joins_multi,
        first,
        between,
        counted,
        alone,
        differs,
        clamped,
        rebound_heaps_ia,
        rebound_tabled,
        rebound_not_multi,
        unsettled,
        apart,
        joined_same,
        joined_multi,
    ] = totals.map(|n| n as f64 / frames);
    let all = joins
        + joins_multi
        + first
        + between
        + counted
        + alone
        + differs
        + clamped
        + rebound_heaps_ia
        + rebound_tabled
        + rebound_not_multi
        + unsettled
        + apart;
    if all == 0.0 {
        return;
    }
    let state = match mode() {
        0 => "off",
        1 => "single",
        _ => "multi",
    };
    let [
        batched,
        lone,
        wait_all,
        wait_copy,
        wait_stages,
        wait_budget,
        left_out,
        moved,
        drained,
    ] = passes;
    tracing::info!(
        "indirect executions per frame: {all:.0}, {joins:.0} same-root + {joins_multi:.0} multi-arg candidates \
         (PORTSIDE_INDIRECT_MERGE={}: {state}), {joined_same:.0} joined-same + {joined_multi:.0} joined-multi; \
         of the others {first:.0} first, {between:.0} between, {counted:.0} counted, {alone:.0} alone, \
         {differs:.0} differs, {clamped:.0} clamped, {rebound_heaps_ia:.0} rebound(heaps/ia), \
         {rebound_tabled:.0} rebound(tabled-view), {rebound_not_multi:.0} rebound(not-multi), \
         {unsettled:.0} unsettled, {apart:.0} apart; \
         clamps {:.1} ({batched:.1} batched + {lone:.1} alone), {drained:.1} with a drain before \
         (waits {:.1}: {wait_all:.1} all, {wait_copy:.1} with copies, {wait_stages:.1} by stage, \
         {wait_budget:.1} budget; {left_out:.1} waits left out; {moved:.1} scratch moves) \
         (PORTSIDE_CLAMP_COPY_SYNCED={}, PORTSIDE_CLAMP_FRESH={})",
        mode(),
        batched + lone,
        wait_all + wait_copy + wait_stages + wait_budget,
        u8::from(crate::draw::copies_synced()),
        u8::from(crate::host::batch_fresh()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const DRAW: u32 = 0;
    const DISPATCH: u32 = 2;
    const MESH: u32 = 10;

    /// A batched dispatch record in slot `slot` of buffer 0x100, after
    /// `calls` title calls, at gpu_epoch 7.
    fn call(calls: u64, slot: u64) -> Call {
        Call {
            calls,
            rebinds: Rebinds {
                constants: [1, 2],
                tables: [3, 4],
                views: [5, 6],
                heaps: 7,
                ia: 8,
            },
            kind: DISPATCH,
            pipeline: 0x5000,
            single: true,
            alone: false,
            clamped: false,
            uses_ia: false,
            multi_capable: true,
            tabled_views: TabledViews::default(),
            epoch: 7,
            buffer: 0x100,
            at: 64 + slot * 32,
            step: 32,
            payload_bytes: 16,
        }
    }

    #[test]
    fn parse_mode_matrix() {
        // Unset defaults to 2 (multi-arg on), unless PORTSIDE_INDIRECT_MULTI=0 clamps to 1.
        assert_eq!(parse_mode(None, None), 2);
        assert_eq!(parse_mode(None, Some("1")), 2);
        assert_eq!(parse_mode(None, Some("0")), 1);
        // Explicit 0 disables all merging regardless of MULTI.
        assert_eq!(parse_mode(Some("0"), None), 0);
        assert_eq!(parse_mode(Some("0"), Some("0")), 0);
        assert_eq!(parse_mode(Some("0"), Some("1")), 0);
        // Explicit 1 enables single-arg only.
        assert_eq!(parse_mode(Some("1"), None), 1);
        assert_eq!(parse_mode(Some("1"), Some("0")), 1);
        assert_eq!(parse_mode(Some("1"), Some("1")), 1);
        // Explicit 2 enables multi-arg unless MULTI=0 clamps to 1.
        assert_eq!(parse_mode(Some("2"), None), 2);
        assert_eq!(parse_mode(Some("2"), Some("1")), 2);
        assert_eq!(parse_mode(Some("2"), Some("0")), 1);
    }

    #[test]
    fn the_next_record_with_nothing_between_joins() {
        let first = call(3, 0);
        let mut run = Run::of(&first, 7, MultiPayload::default());
        assert!(run.settled);
        let second = call(3, 1);
        assert_eq!(verdict(Some(&run), &second), Verdict::Joins);
        run.join(&second, second.epoch, false, MultiPayload::default());
        assert_eq!((run.records, run.next(), run.varying_roots), (2, 64 + 2 * 32, false));
        // The third follows the second.
        assert_eq!(verdict(Some(&run), &call(3, 2)), Verdict::Joins);
        // Not the second again, nor one past the next.
        assert_eq!(verdict(Some(&run), &call(3, 1)), Verdict::Apart);
        assert_eq!(verdict(Some(&run), &call(3, 3)), Verdict::Apart);
    }

    #[test]
    fn the_first_of_a_list_joins_nothing() {
        assert_eq!(verdict(None, &call(0, 0)), Verdict::First);
    }

    #[test]
    fn a_title_call_between_keeps_them_apart() {
        let run = Run::of(&call(3, 0), 7, MultiPayload::default());
        assert_eq!(verdict(Some(&run), &call(4, 1)), Verdict::Between);
    }

    #[test]
    fn counts_and_more_records_keep_them_apart() {
        let run = Run::of(&call(3, 0), 7, MultiPayload::default());
        let counted = Call { single: false, ..call(3, 1) };
        assert_eq!(verdict(Some(&run), &counted), Verdict::Counted);
        let run = Run::of(&Call { single: false, ..call(3, 0) }, 7, MultiPayload::default());
        assert_eq!(verdict(Some(&run), &call(3, 1)), Verdict::Counted);
    }

    #[test]
    fn executions_kept_alone_join_nothing() {
        let run = Run::of(&call(3, 0), 7, MultiPayload::default());
        assert_eq!(verdict(Some(&run), &Call { alone: true, ..call(3, 1) }), Verdict::Alone);
        let run = Run::of(&Call { alone: true, ..call(3, 0) }, 7, MultiPayload::default());
        assert_eq!(verdict(Some(&run), &call(3, 1)), Verdict::Alone);
    }

    #[test]
    fn another_kind_or_pipeline_keeps_them_apart() {
        let run = Run::of(&call(3, 0), 7, MultiPayload::default());
        assert_eq!(verdict(Some(&run), &Call { kind: DRAW, ..call(3, 1) }), Verdict::Differs);
        assert_eq!(verdict(Some(&run), &Call { pipeline: 0x6000, ..call(3, 1) }), Verdict::Differs);
    }

    #[test]
    fn varying_constants_tables_and_cbv_views_join_multi() {
        let mut first = call(3, 0);
        first.tabled_views.push(0x1000);
        let mut run = Run::of(&first, 7, MultiPayload::default());

        // Varying compute root constants.
        let mut next = Call { ..call(3, 1) };
        next.tabled_views = first.tabled_views;
        next.rebinds.constants[1] += 1;
        assert_eq!(verdict(Some(&run), &next), Verdict::JoinsMulti);

        // Varying compute descriptor table.
        let mut next_table = Call { ..call(3, 1) };
        next_table.tabled_views = first.tabled_views;
        next_table.rebinds.tables[1] += 1;
        assert_eq!(verdict(Some(&run), &next_table), Verdict::JoinsMulti);

        // Varying compute root CBV while tabled_views stay identical.
        let mut next_cbv = Call { ..call(3, 1) };
        next_cbv.tabled_views = first.tabled_views;
        next_cbv.rebinds.views[1] += 1;
        assert_eq!(verdict(Some(&run), &next_cbv), Verdict::JoinsMulti);

        // Joining multi sets varying_roots = true and carries counters forward.
        let mut payload = MultiPayload::default();
        assert!(payload.push_slice(&[1, 2, 3, 4]));
        run.join(&next_cbv, 7, true, payload);
        assert!(run.varying_roots);
        assert_eq!(run.last_payload.as_slice(), &[1, 2, 3, 4]);
        let mut third = Call { ..next_cbv };
        third.at = 64 + 2 * 32;
        assert_eq!(verdict(Some(&run), &third), Verdict::Joins);
    }

    #[test]
    fn opposite_side_rebinds_and_non_ia_rebinds_are_ignored() {
        // Compute run ignores graphics root rebinds and IA rebinds.
        let run = Run::of(&call(3, 0), 7, MultiPayload::default());
        let mut next = call(3, 1);
        next.rebinds.constants[0] += 5;
        next.rebinds.tables[0] += 5;
        next.rebinds.views[0] += 5;
        next.rebinds.ia += 5;
        assert_eq!(verdict(Some(&run), &next), Verdict::Joins);

        // Mesh run (`uses_ia == false`) ignores compute rebinds and IA rebinds.
        let mesh0 = Call { kind: MESH, uses_ia: false, ..call(3, 0) };
        let mesh_run = Run::of(&mesh0, 7, MultiPayload::default());
        let mut mesh1 = Call { kind: MESH, uses_ia: false, ..call(3, 1) };
        mesh1.rebinds.constants[1] += 3;
        mesh1.rebinds.tables[1] += 3;
        mesh1.rebinds.views[1] += 3;
        mesh1.rebinds.ia += 3;
        assert_eq!(verdict(Some(&mesh_run), &mesh1), Verdict::Joins);

        // Regular draw (`uses_ia == true`) rejects IA rebinds.
        let draw0 = Call { kind: DRAW, uses_ia: true, ..call(3, 0) };
        let draw_run = Run::of(&draw0, 7, MultiPayload::default());
        let mut draw1 = Call { kind: DRAW, uses_ia: true, ..call(3, 1) };
        draw1.rebinds.ia += 1;
        assert_eq!(verdict(Some(&draw_run), &draw1), Verdict::ReboundHeapsOrIa);

        // Heap rebinds are always rejected.
        let mut heap_changed = call(3, 1);
        heap_changed.rebinds.heaps += 1;
        assert_eq!(verdict(Some(&run), &heap_changed), Verdict::ReboundHeapsOrIa);
    }

    #[test]
    fn tabled_view_changes_and_not_multi_are_rejected() {
        let mut first = call(3, 0);
        first.tabled_views.push(0x1000);
        let run = Run::of(&first, 7, MultiPayload::default());

        // Differing tabled_views with views_changed -> ReboundTabledView.
        let mut diff_view = call(3, 1);
        diff_view.rebinds.views[1] += 1;
        diff_view.tabled_views.push(0x2000);
        assert_eq!(verdict(Some(&run), &diff_view), Verdict::ReboundTabledView);

        // Overflowed tabled_views with views_changed -> ReboundTabledView.
        let mut overflow_view = call(3, 1);
        overflow_view.rebinds.views[1] += 1;
        overflow_view.tabled_views = first.tabled_views;
        overflow_view.tabled_views.overflow = true;
        assert_eq!(verdict(Some(&run), &overflow_view), Verdict::ReboundTabledView);

        // Non-multi-capable pipeline with root changes -> ReboundNotMulti.
        let mut not_multi = call(3, 1);
        not_multi.tabled_views = first.tabled_views;
        not_multi.rebinds.constants[1] += 1;
        not_multi.multi_capable = false;
        assert_eq!(verdict(Some(&run), &not_multi), Verdict::ReboundNotMulti);
    }

    #[test]
    fn a_record_clamped_by_a_pass_of_its_own_does_not_join() {
        let run = Run::of(&call(3, 0), 7, MultiPayload::default());
        assert_eq!(verdict(Some(&run), &Call { clamped: true, ..call(3, 1) }), Verdict::Clamped);
    }

    #[test]
    fn a_binding_that_changed_the_list_keeps_the_next_apart() {
        // Its binding moved gpu_epoch from 7 to 8 (a barrier ran).
        let mut run = Run::of(&call(3, 0), 8, MultiPayload::default());
        assert!(!run.settled);
        assert_eq!(verdict(Some(&run), &Call { epoch: 8, ..call(3, 1) }), Verdict::Unsettled);
        // Settled, but something moved gpu_epoch since.
        run = Run::of(&call(3, 0), 7, MultiPayload::default());
        assert_eq!(verdict(Some(&run), &Call { epoch: 9, ..call(3, 1) }), Verdict::Unsettled);
        // Multi-arg candidate also rejects an intervening gpu_epoch jump.
        let mut multi_jumped = Call { epoch: 9, ..call(3, 1) };
        multi_jumped.rebinds.constants[1] += 1;
        assert_eq!(verdict(Some(&run), &multi_jumped), Verdict::Unsettled);
        // A second execution whose binding settles starts a run the third can join.
        let second = Call { epoch: 8, ..call(3, 1) };
        let mut run = Run::of(&second, 8, MultiPayload::default());
        assert_eq!(verdict(Some(&run), &Call { epoch: 8, ..call(3, 2) }), Verdict::Joins);
        // A joined execution whose preparation moved gpu_epoch unsettles the run.
        run.join(&Call { epoch: 8, ..call(3, 2) }, 9, false, MultiPayload::default());
        assert_eq!(verdict(Some(&run), &Call { epoch: 9, ..call(3, 3) }), Verdict::Unsettled);
    }

    #[test]
    fn records_must_follow_in_the_same_buffer_at_the_same_step_and_payload() {
        let run = Run::of(&call(3, 0), 7, MultiPayload::default());
        assert_eq!(verdict(Some(&run), &Call { buffer: 0x200, ..call(3, 1) }), Verdict::Apart);
        assert_eq!(verdict(Some(&run), &Call { step: 48, at: 64 + 48, ..call(3, 1) }), Verdict::Apart);
        assert_eq!(verdict(Some(&run), &Call { payload_bytes: 0, ..call(3, 1) }), Verdict::Apart);
        assert_eq!(verdict(Some(&run), &call(3, 0)), Verdict::Apart);
    }

    #[test]
    fn the_title_calls_come_first_among_the_reasons() {
        let run = Run::of(&call(3, 0), 8, MultiPayload::default());
        let other = Call {
            kind: DRAW,
            clamped: true,
            single: false,
            epoch: 9,
            buffer: 0x200,
            ..call(4, 5)
        };
        assert_eq!(verdict(Some(&run), &other), Verdict::Between);
    }

    #[test]
    fn multi_payload_packing_and_bounds() {
        let mut p = MultiPayload::default();
        assert_eq!(p.len(), 0);
        assert!(p.push_slice(&[0x11, 0x22]));
        assert!(p.push_u64(0x1122_3344_5566_7788));
        assert_eq!(p.as_slice(), &[0x11, 0x22, 0x5566_7788, 0x1122_3344]);
        assert_eq!(p.len(), 4);
        assert!(p.push_slice(&[7; 60]));
        assert_eq!(p.len(), 64);
        assert!(!p.push_slice(&[9]));
        assert_eq!(p.len(), 64);
    }

    #[test]
    fn heap_root_view_rebind_with_empty_tabled_views_joins_multi() {
        // SM 6.6 `USER_ROOT_SRV` / `USER_ROOT_UAV` pipelines have empty
        // `tabled_views`: changing a graphics root view (`rebinds.views[0]`)
        // carries the heap slot index inside `user_data` constants, so the next
        // mesh draw must return `Verdict::JoinsMulti` (not `ReboundTabledView`).
        let first = Call {
            kind: MESH,
            uses_ia: false,
            tabled_views: TabledViews::default(),
            ..call(3, 0)
        };
        let run = Run::of(&first, 7, MultiPayload::default());

        let mut next = Call {
            kind: MESH,
            uses_ia: false,
            tabled_views: TabledViews::default(),
            ..call(3, 1)
        };
        next.rebinds.views[0] += 1;
        assert_eq!(verdict(Some(&run), &next), Verdict::JoinsMulti);
    }

    fn payload_words(words: &[u32]) -> MultiPayload {
        let mut p = MultiPayload::default();
        assert!(p.push_slice(words));
        p
    }

    fn bucket_meta(pipeline_key: usize, kind: u8, payload_dwords: u32) -> BucketMeta {
        let mut static_roots = StaticRoots::default();
        assert!(static_roots.push(StaticRoot {
            param: 3,
            kind: StaticRootKind::Srv,
            gpu_addr: 0x1000_0000 + pipeline_key as u64,
        }));
        BucketMeta {
            pipeline_key,
            kind,
            reorder_safe: true,
            pso: None,
            root: None,
            multi_sig: None,
            stride: (payload_dwords + 3) * 4,
            payload_dwords,
            static_roots,
            tabled_views: TabledViews::default(),
            calls: 10,
            epoch: 7,
            heaps: 5,
        }
    }

    fn staged(source_id: u64, source_offset: u64, words: &[u32]) -> StagedCall {
        StagedCall {
            source_id,
            source_offset,
            payload: payload_words(words),
        }
    }

    #[test]
    fn indirect_buckets_interleave_compute_and_mesh_in_fifo_order() {
        let mut buckets = IndirectBuckets::default();
        let headroom = BatchHeadroom::full_multi();
        assert!(buckets.is_empty());

        // Compute interleaving: A0, B0, A1, B1, C0, A2 -> FIFO [A0, A1, A2], [B0, B1], [C0].
        let meta_a = bucket_meta(0xA000, KIND_DISPATCH, 4);
        let meta_b = bucket_meta(0xB000, KIND_DISPATCH, 2);
        let meta_c = bucket_meta(0xC000, KIND_DISPATCH, 4);

        let a0 = staged(1, 0, &[1, 2, 3, 4]);
        let b0 = staged(2, 32, &[10, 20]);
        let a1 = staged(1, 64, &[5, 6, 7, 8]);
        let b1 = staged(2, 96, &[30, 40]);
        let c0 = staged(3, 128, &[9, 9, 9, 9]);
        let a2 = staged(1, 160, &[11, 12, 13, 14]);

        assert_eq!(buckets.push_or_flush(&meta_a, a0, headroom), PushOutcome::Opened { bucket: 0 });
        assert_eq!(buckets.push_or_flush(&meta_b, b0, headroom), PushOutcome::Opened { bucket: 1 });
        assert_eq!(buckets.push_or_flush(&meta_a, a1, headroom), PushOutcome::Appended { bucket: 0, items: 2 });
        assert_eq!(buckets.push_or_flush(&meta_b, b1, headroom), PushOutcome::Appended { bucket: 1, items: 2 });
        assert_eq!(buckets.push_or_flush(&meta_c, c0, headroom), PushOutcome::Opened { bucket: 2 });
        assert_eq!(buckets.push_or_flush(&meta_a, a2, headroom), PushOutcome::Appended { bucket: 0, items: 3 });

        assert_eq!(buckets.len(), 3);
        assert_eq!(buckets.kind(), KIND_DISPATCH);
        assert_eq!(buckets.reserved_jobs(), 6);
        assert_eq!(
            buckets.reserved_dst_bytes(),
            3 * meta_a.stride + 2 * meta_b.stride + meta_c.stride
        );
        assert_eq!(buckets.reserved_payload_dwords(), 3 * 4 + 2 * 2 + 4);

        // Mixing MESH into an active DISPATCH burst triggers BurstChanged flush.
        let mesh_a = bucket_meta(0xD000, KIND_MESH, 4);
        assert_eq!(
            buckets.push_or_flush(&mesh_a, staged(1, 0, &[1, 2, 3, 4]), headroom),
            PushOutcome::FlushFirst(BucketFlushReason::BurstChanged)
        );
        // Plain DRAW / DRAW_INDEXED are never bucketed.
        let draw_meta = bucket_meta(0xE000, DRAW as u8, 4);
        assert_eq!(
            buckets.push_or_flush(&draw_meta, staged(1, 0, &[1, 2, 3, 4]), headroom),
            PushOutcome::FlushFirst(BucketFlushReason::UnsupportedOrUnsafe)
        );

        let drained: Vec<IndirectBucket> = buckets.drain_fifo().collect();
        assert!(buckets.is_empty());
        assert_eq!(
            (
                buckets.reserved_jobs(),
                buckets.reserved_dst_bytes(),
                buckets.reserved_payload_dwords(),
            ),
            (0, 0, 0)
        );
        assert_eq!(drained.len(), 3);
        assert_eq!(drained[0].pipeline_key, 0xA000);
        assert_eq!(drained[0].items, vec![a0, a1, a2]);
        assert_eq!(drained[0].static_roots, meta_a.static_roots);
        assert_eq!(drained[1].pipeline_key, 0xB000);
        assert_eq!(drained[1].items, vec![b0, b1]);
        assert_eq!(drained[2].pipeline_key, 0xC000);
        assert_eq!(drained[2].items, vec![c0]);

        // Reorder-safe MESH interleaving: M_A0, M_B0, M_A1, M_B1 -> FIFO [M_A0, M_A1], [M_B0, M_B1].
        let mesh_b = bucket_meta(0xD100, KIND_MESH, 4);
        let ma0 = staged(4, 0, &[101, 102, 103, 104]);
        let mb0 = staged(5, 32, &[201, 202, 203, 204]);
        let ma1 = staged(4, 64, &[105, 106, 107, 108]);
        let mb1 = staged(5, 96, &[205, 206, 207, 208]);

        assert_eq!(buckets.push_or_flush(&mesh_a, ma0, headroom), PushOutcome::Opened { bucket: 0 });
        assert_eq!(buckets.push_or_flush(&mesh_b, mb0, headroom), PushOutcome::Opened { bucket: 1 });
        assert_eq!(buckets.push_or_flush(&mesh_a, ma1, headroom), PushOutcome::Appended { bucket: 0, items: 2 });
        assert_eq!(buckets.push_or_flush(&mesh_b, mb1, headroom), PushOutcome::Appended { bucket: 1, items: 2 });
        assert_eq!(buckets.kind(), KIND_MESH);

        // Non-reorder-safe mesh (e.g. alpha-blended or scissor-tested) triggers flush.
        let mut unsafe_mesh = mesh_a.clone();
        unsafe_mesh.reorder_safe = false;
        assert_eq!(
            buckets.push_or_flush(&unsafe_mesh, ma0, headroom),
            PushOutcome::FlushFirst(BucketFlushReason::UnsupportedOrUnsafe)
        );
        // Switching back to DISPATCH triggers BurstChanged flush.
        assert_eq!(
            buckets.push_or_flush(&meta_a, a0, headroom),
            PushOutcome::FlushFirst(BucketFlushReason::BurstChanged)
        );

        let drained_mesh: Vec<IndirectBucket> = buckets.drain_fifo().collect();
        assert_eq!(drained_mesh.len(), 2);
        assert_eq!((drained_mesh[0].pipeline_key, drained_mesh[0].kind), (0xD000, KIND_MESH));
        assert_eq!(drained_mesh[0].items, vec![ma0, ma1]);
        assert_eq!((drained_mesh[1].pipeline_key, drained_mesh[1].kind), (0xD100, KIND_MESH));
        assert_eq!(drained_mesh[1].items, vec![mb0, mb1]);
    }

    #[test]
    fn indirect_buckets_flush_on_epoch_heaps_tabled_views_mismatch_and_cap() {
        let mut buckets = IndirectBuckets::default();
        let headroom = BatchHeadroom::full_multi();

        // Fill up to `MAX_BUCKETS` (8) distinct PSOs.
        for i in 0..MAX_BUCKETS {
            let meta = bucket_meta(0x10000 + i * 0x100, KIND_DISPATCH, 4);
            assert_eq!(
                buckets.push_or_flush(&meta, staged(1, i as u64 * 32, &[i as u32; 4]), headroom),
                PushOutcome::Opened { bucket: i }
            );
        }
        assert_eq!(buckets.len(), MAX_BUCKETS);

        // A 9th distinct PSO triggers BucketCapReached.
        let ninth = bucket_meta(0x99999, KIND_DISPATCH, 4);
        assert_eq!(
            buckets.push_or_flush(&ninth, staged(1, 0, &[9; 4]), headroom),
            PushOutcome::FlushFirst(BucketFlushReason::BucketCapReached)
        );

        // Matching an existing bucket while at capacity still appends cleanly.
        let mut match3 = bucket_meta(0x10300, KIND_DISPATCH, 4);
        assert_eq!(
            buckets.push_or_flush(&match3, staged(1, 512, &[33; 4]), headroom),
            PushOutcome::Appended { bucket: 3, items: 2 }
        );

        // Epoch jump (intervening barrier), title call jump, heap rebind, and
        // tabled_views change all force BurstChanged without mutating active buckets.
        let mut epoch_jump = match3.clone();
        epoch_jump.epoch += 1;
        assert_eq!(
            buckets.push_or_flush(&epoch_jump, staged(1, 0, &[1; 4]), headroom),
            PushOutcome::FlushFirst(BucketFlushReason::BurstChanged)
        );

        let mut call_jump = match3.clone();
        call_jump.calls += 1;
        assert_eq!(
            buckets.push_or_flush(&call_jump, staged(1, 0, &[1; 4]), headroom),
            PushOutcome::FlushFirst(BucketFlushReason::BurstChanged)
        );

        let mut heap_jump = match3.clone();
        heap_jump.heaps += 1;
        assert_eq!(
            buckets.push_or_flush(&heap_jump, staged(1, 0, &[1; 4]), headroom),
            PushOutcome::FlushFirst(BucketFlushReason::BurstChanged)
        );

        let mut tv_changed = match3.clone();
        tv_changed.tabled_views.push(0xABCD_0000);
        assert_eq!(
            buckets.push_or_flush(&tv_changed, staged(1, 0, &[1; 4]), headroom),
            PushOutcome::FlushFirst(BucketFlushReason::BurstChanged)
        );

        // Overflowed tabled_views forces UnsupportedOrUnsafe.
        let mut tv_overflow = match3.clone();
        tv_overflow.tabled_views.overflow = true;
        assert_eq!(
            buckets.push_or_flush(&tv_overflow, staged(1, 0, &[1; 4]), headroom),
            PushOutcome::FlushFirst(BucketFlushReason::UnsupportedOrUnsafe)
        );

        // Differing static_roots on the same PSO forces BucketMismatch.
        match3.static_roots.entries[0].gpu_addr += 0x1000;
        assert_eq!(
            buckets.push_or_flush(&match3, staged(1, 0, &[1; 4]), headroom),
            PushOutcome::FlushFirst(BucketFlushReason::BucketMismatch)
        );

        // `drain_fifo_into` / `drain_fifo` / `clear` retain Vec capacity.
        let cap = buckets.buckets.capacity();
        assert!(cap >= MAX_BUCKETS);
        let mut out = Vec::new();
        buckets.drain_fifo_into(&mut out);
        assert!(buckets.is_empty());
        assert_eq!(out.len(), MAX_BUCKETS);
        assert_eq!(out[3].items.len(), 2);
        assert_eq!(buckets.buckets.capacity(), cap);

        assert_eq!(
            buckets.push_or_flush(&ninth, staged(1, 0, &[9; 4]), headroom),
            PushOutcome::Opened { bucket: 0 }
        );
        buckets.clear();
        assert!(buckets.is_empty());
        assert_eq!(buckets.buckets.capacity(), cap);
    }

    #[test]
    fn indirect_buckets_headroom_guards_jobs_dst_bytes_and_payload_dwords() {
        let full = BatchHeadroom::full_multi();
        assert_eq!(full.jobs, super::super::batch::JOBS);
        assert_eq!(
            full.dst_bytes,
            super::super::batch::DST_BYTES_MULTI - super::super::batch::DST_TAIL_SLACK
        );
        assert_eq!(
            full.payload_dwords,
            ((super::super::batch::TABLE_MULTI as u32) - super::super::batch::PAYLOAD_BASE) / 4
        );

        let meta = bucket_meta(0xA000, KIND_DISPATCH, 4); // stride = 28 bytes, payload = 4 dwords
        let item = staged(1, 0, &[1, 2, 3, 4]);

        // (a) Job-count ceiling triggers HeadroomExceeded on 3rd item.
        let mut buckets = IndirectBuckets::default();
        let tight_jobs = BatchHeadroom { jobs: 2, dst_bytes: 1024, payload_dwords: 1024 };
        assert_eq!(buckets.push_or_flush(&meta, item, tight_jobs), PushOutcome::Opened { bucket: 0 });
        assert_eq!(buckets.push_or_flush(&meta, item, tight_jobs), PushOutcome::Appended { bucket: 0, items: 2 });
        assert_eq!(
            buckets.push_or_flush(&meta, item, tight_jobs),
            PushOutcome::FlushFirst(BucketFlushReason::HeadroomExceeded)
        );
        assert_eq!(buckets.total_items(), 2);
        let drained: Vec<_> = buckets.drain_fifo().collect();
        assert_eq!(drained[0].items.len(), 2);

        // (b) Scratch dst_bytes ceiling triggers HeadroomExceeded before overflowing.
        let tight_dst = BatchHeadroom { jobs: 100, dst_bytes: meta.stride * 2 + 12, payload_dwords: 1024 };
        assert_eq!(buckets.push_or_flush(&meta, item, tight_dst), PushOutcome::Opened { bucket: 0 });
        assert_eq!(buckets.push_or_flush(&meta, item, tight_dst), PushOutcome::Appended { bucket: 0, items: 2 });
        assert_eq!(
            buckets.push_or_flush(&meta, item, tight_dst),
            PushOutcome::FlushFirst(BucketFlushReason::HeadroomExceeded)
        );
        buckets.clear();

        // (c) Inline payload dword ceiling triggers HeadroomExceeded before overflowing TABLE_MULTI.
        let tight_pay = BatchHeadroom { jobs: 100, dst_bytes: 4096, payload_dwords: 7 };
        assert_eq!(buckets.push_or_flush(&meta, item, tight_pay), PushOutcome::Opened { bucket: 0 });
        assert_eq!(
            buckets.push_or_flush(&meta, item, tight_pay),
            PushOutcome::FlushFirst(BucketFlushReason::HeadroomExceeded)
        );
        // Draining resets reservations so the rejected call fits in a fresh batch.
        let _ = buckets.drain_fifo().count();
        assert_eq!(buckets.push_or_flush(&meta, item, tight_pay), PushOutcome::Opened { bucket: 0 });
    }

    #[test]
    fn direct_dispatch_run_batches_single_multi_incompatibility_and_cap_256_split() {
        let mut run = DirectDispatchRun::default();
        assert!(run.is_empty());
        assert_eq!(run.flush_kind(), DirectFlushKind::Empty);

        let mut static_roots = StaticRoots::default();
        assert!(static_roots.push(StaticRoot {
            param: 2,
            kind: StaticRootKind::Srv,
            gpu_addr: 0xDEAD_BEEF_0000,
        }));
        let meta = DirectDispatchMeta {
            pipeline_key: 0x7000,
            pso: None,
            root: None,
            multi_sig: None,
            stride_dwords: 7, // 4 payload dwords + 3 dispatch group dwords
            static_roots,
            calls: 42,
            epoch: 9,
            heaps: 3,
            tabled_views: TabledViews::default(),
        };

        // Invalid layout (payload dwords + 3 != stride_dwords) is rejected immediately.
        let bad_payload = payload_words(&[1, 2]);
        assert_eq!(
            run.push_or_flush(&meta, &bad_payload, [1, 1, 1]),
            DirectPushOutcome::FlushFirst(DirectFlushReason::Invalid)
        );
        assert!(run.is_empty());

        // Single dispatch -> `DirectFlushKind::Single([8, 4, 2])` (normal `Dispatch` fast path).
        let p0 = payload_words(&[10, 20, 30, 40]);
        assert_eq!(run.push_or_flush(&meta, &p0, [8, 4, 2]), DirectPushOutcome::Started);
        assert_eq!(run.count(), 1);
        assert_eq!(run.single_groups(), Some([8, 4, 2]));
        assert_eq!(run.single_payload(), Some(&[10, 20, 30, 40][..]));
        assert_eq!(run.flush_kind(), DirectFlushKind::Single([8, 4, 2]));

        // Second identical-PSO dispatch upgrades to `DirectFlushKind::Multi`.
        let p1 = payload_words(&[50, 60, 70, 80]);
        assert_eq!(run.push_or_flush(&meta, &p1, [16, 1, 1]), DirectPushOutcome::Appended(2));
        assert_eq!(run.single_groups(), None);
        assert_eq!(
            run.flush_kind(),
            DirectFlushKind::Multi {
                count: 2,
                stride_bytes: 28,
                byte_len: 56,
            }
        );
        assert_eq!(run.dwords(), &[10, 20, 30, 40, 8, 4, 2, 50, 60, 70, 80, 16, 1, 1]);

        // Incompatibility checks: PSO, epoch, calls, heaps, tabled_views, static_roots.
        let mut diff_pso = meta.clone();
        diff_pso.pipeline_key = 0x8000;
        assert_eq!(
            run.push_or_flush(&diff_pso, &p0, [1, 1, 1]),
            DirectPushOutcome::FlushFirst(DirectFlushReason::Incompatible)
        );
        let mut diff_epoch = meta.clone();
        diff_epoch.epoch += 1;
        assert_eq!(
            run.push_or_flush(&diff_epoch, &p0, [1, 1, 1]),
            DirectPushOutcome::FlushFirst(DirectFlushReason::Incompatible)
        );
        let mut diff_heaps = meta.clone();
        diff_heaps.heaps += 1;
        assert_eq!(
            run.push_or_flush(&diff_heaps, &p0, [1, 1, 1]),
            DirectPushOutcome::FlushFirst(DirectFlushReason::Incompatible)
        );
        let mut diff_tv = meta.clone();
        diff_tv.tabled_views.push(0x5555);
        assert_eq!(
            run.push_or_flush(&diff_tv, &p0, [1, 1, 1]),
            DirectPushOutcome::FlushFirst(DirectFlushReason::Incompatible)
        );
        let mut diff_static = meta.clone();
        diff_static.static_roots.entries[0].gpu_addr += 4;
        assert_eq!(
            run.push_or_flush(&diff_static, &p0, [1, 1, 1]),
            DirectPushOutcome::FlushFirst(DirectFlushReason::Incompatible)
        );

        // Cap-256 split test: 300 identical dispatches split cleanly into 256 + 44.
        run.clear();
        let mut flushes = Vec::new();
        for i in 0..300u32 {
            let p = payload_words(&[i, i + 1, i + 2, i + 3]);
            let g = [i + 1, 1, 1];
            match run.push_or_flush(&meta, &p, g) {
                DirectPushOutcome::Started | DirectPushOutcome::Appended(_) => {}
                DirectPushOutcome::FlushFirst(DirectFlushReason::CapReached) => {
                    assert_eq!(run.count(), DIRECT_DISPATCH_CAP);
                    assert_eq!(
                        run.flush_kind(),
                        DirectFlushKind::Multi {
                            count: DIRECT_DISPATCH_CAP,
                            stride_bytes: 28,
                            byte_len: u64::from(DIRECT_DISPATCH_CAP) * 28,
                        }
                    );
                    let cap_before = run.dwords.capacity();
                    flushes.push(run.count());
                    run.clear();
                    assert_eq!(run.dwords.capacity(), cap_before);
                    assert_eq!(run.push_or_flush(&meta, &p, g), DirectPushOutcome::Started);
                }
                other => panic!("unexpected outcome at {i}: {other:?}"),
            }
        }
        flushes.push(run.count());
        assert_eq!(flushes, vec![256, 44]);
        assert_eq!(run.dwords()[0..7], [256, 257, 258, 259, 257, 1, 1]);
        let last = 43 * 7;
        assert_eq!(run.dwords()[last..last + 7], [299, 300, 301, 302, 300, 1, 1]);
    }

    #[test]
    fn tabled_views_static_roots_and_multi_payload_prefix_eq() {
        // `TabledViews::eq` compares only populated prefix `0..len`.
        let mut a = TabledViews::default();
        let mut b = TabledViews {
            addrs: [0xDEAD; 8],
            len: 0,
            overflow: false,
        };
        assert_eq!(a, b);
        a.push(0x1234);
        b.addrs[0] = 0x1234;
        b.len = 1;
        assert_eq!(a, b);
        b.addrs[0] = 0x5678;
        assert_ne!(a, b);

        // `StaticRoots` enforces MAX_STATIC_ROOTS (8) and compares populated prefix only.
        let mut sr1 = StaticRoots::default();
        let mut sr2 = StaticRoots::default();
        sr2.entries[0].gpu_addr = 0xBEEF;
        assert_eq!(sr1, sr2);
        for i in 0..MAX_STATIC_ROOTS {
            assert!(sr1.push(StaticRoot {
                param: i as u32,
                kind: StaticRootKind::Srv,
                gpu_addr: 0x1000 + i as u64,
            }));
        }
        assert!(!sr1.push(StaticRoot {
            param: 9,
            kind: StaticRootKind::Uav,
            gpu_addr: 0x9999,
        }));
        assert_eq!(sr1.len(), MAX_STATIC_ROOTS);

        // `MultiPayload` equality & copy_from only inspect initialized prefix.
        let mut p1 = MultiPayload::default();
        let mut p2 = MultiPayload::default();
        assert_eq!(p1, p2);
        assert!(p1.push_u64(0xCAFE_BABE_1234_5678));
        assert_ne!(p1, p2);
        p2.copy_from(&p1);
        assert_eq!(p1, p2);
        assert_eq!(p2.as_slice(), &[0x1234_5678, 0xCAFE_BABE]);
    }

    #[test]
    fn sharded_counts_reconstruct_exact_verdict_totals() {
        let shards = [const { CounterShard::new() }; 4];
        count_in(&shards[0], Verdict::Joins, true, false);
        count_in(&shards[1], Verdict::Joins, true, false);
        count_in(&shards[2], Verdict::Joins, false, false);
        count_in(&shards[0], Verdict::JoinsMulti, true, true);
        count_in(&shards[1], Verdict::JoinsMulti, true, true);
        count_in(&shards[3], Verdict::JoinsMulti, true, true);
        count_in(&shards[2], Verdict::JoinsMulti, false, false);
        count_in(&shards[3], Verdict::Differs, false, false);
        let totals = drain_shards(&shards);
        assert_eq!(totals[Verdict::Joins as usize], 3);
        assert_eq!(totals[JOINED_SAME], 2);
        assert_eq!(totals[Verdict::JoinsMulti as usize], 4);
        assert_eq!(totals[JOINED_MULTI], 3);
        assert_eq!(totals[Verdict::Differs as usize], 1);
        assert_eq!(drain_shards(&shards), [0u64; 15]);
    }
}
