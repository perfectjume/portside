//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use portside_shader::resource::RootIndexedView;
use portside_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
    /// The shader reads the table's constant buffers at the view-heap index
    /// the host gives (`USER_TABLE_CBV`): the slot of the first and how many
    /// from it up to the last. Unless it also reads one at an offset it
    /// computes (`cbv_computed`), the host may make them apart, the table's
    /// other views staying in the title's own slots.
    cbv_apart: Option<(u32, u32)>,
    cbv_computed: bool,
}

impl TablePlan {
    pub(crate) fn new(
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        user_data: &[portside_shader::emit::UserData],
        cbv_computed: &[u8],
    ) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
                cbv_apart: None,
                cbv_computed: cbv_computed.contains(&slot),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for u in user_data {
            if u.root != RootType::Other(portside_shader::emit::USER_TABLE_CBV) {
                continue;
            }
            if let Ok(i) = slots.binary_search(&u.slot) {
                groups[i].cbv_apart = Some((u.dword & 0xFFFF, u.dword >> 16));
            }
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self { groups, direct }
    }
}

/// `PORTSIDE_TABLE_STATS=1` (measurement; off by default): what the tables made afresh in
/// dynamic slots hold - how many slots of them are constant buffers, and how many slots only
/// their constant buffers' span (first to last) or the table's start up to its last constant
/// buffer would take. Shown on a line of its own beside the frame line.
fn table_stats() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_TABLE_STATS").is_some_and(|v| v == "1"))
}

/// Tables made afresh, their slots, their constant buffers, the tables holding one, those
/// tables' constant-buffer spans and their slots up to the last constant buffer; then
/// draws' tables holding constant buffers by the way they went: [6] apart, [7] the slots
/// made apart, whole for [8] no word, [9] read at a computed offset, [10] indexed, [11] too
/// long a span, [12] past the title's slots the host has, [13] apart switched off.
static TABLE_STATS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

/// [`TABLE_STATS`] since the last call, when [`table_stats`] is on.
pub(crate) fn take_table_stats() -> Option<[u64; 14]> {
    table_stats().then(|| TABLE_STATS.each_ref().map(|c| c.swap(0, Ordering::Relaxed)))
}

impl TableGroup {
    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default, PartialEq)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`PORTSIDE_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`PORTSIDE_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("PORTSIDE_EARLY_TEXTURES_MS", 12), ms("PORTSIDE_BAKE_TEXTURES_MS", 1500))
    })
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`PORTSIDE_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`PORTSIDE_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// The counts [`State::bring_bake_sources`] keeps, since the start: bake
/// draws; sources found; of them, already what title memory holds; slots
/// that showed another view; textures without a host copy yet; host
/// written textures published; sources whose memory is not mapped; host
/// copies that held other bytes; uploads that could not be made.
const BAKE_SOURCE_COUNTS: usize = 9;
static BAKE_SOURCES: [AtomicU64; BAKE_SOURCE_COUNTS] = [const { AtomicU64::new(0) }; BAKE_SOURCE_COUNTS];

/// The records of its decorations a bake reads ([`State::bake_sources`]),
/// from the words of a constant buffer of its: the first and the end record
/// at byte 0x78, if they make a range of at most 256 records.
fn bake_record_range(constants: &[u32]) -> Option<(u32, u32)> {
    const RANGE_AT: usize = 0x78 / 4;
    const MOST_RECORDS: u32 = 256;
    match constants.get(RANGE_AT..RANGE_AT + 2) {
        Some(&[first, end]) if end > first && end - first <= MOST_RECORDS => Some((first, end)),
        _ => None,
    }
}

/// The slot numbers among `words` (each once, in the order they come: the
/// constants' first, at most 1,024): those not 0 that `names_texture` says
/// hold a texture view.
fn bake_candidates(words: Vec<u32>, names_texture: impl Fn(u32) -> bool) -> Vec<u32> {
    const MOST_SOURCES: usize = 1024;
    let mut seen = std::collections::HashSet::new();
    words
        .into_iter()
        .filter(|&w| w != 0 && seen.insert(w) && names_texture(w))
        .take(MOST_SOURCES)
        .collect()
}

/// Says why a bake's source could not be brought up to date (the first
/// 64 times): the bake reads it as it stands.
fn bake_source_failed(index: u32, view: &View, why: &str) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 64 {
        let text: String = format!("{view:?}").chars().take(200).collect();
        tracing::warn!(slot = index, frame = crate::frame::current(), "a decoration bake's source was not brought up to date: {why}; {text}");
    }
}

/// Adds one bake's counts to [`BAKE_SOURCES`] and says them: every bake
/// that found a source not up to date (the first 256), and the totals at
/// bakes 1, 2, 4, 8 ...
fn note_bake_sources(frame: u64, n: [u64; BAKE_SOURCE_COUNTS]) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let all: Vec<u64> = BAKE_SOURCES
        .iter()
        .zip(n)
        .map(|(total, one)| total.fetch_add(one, Ordering::Relaxed) + one)
        .collect();
    let stale = n[3] + n[4] + n[7] + n[5];
    if stale > 0 && SAID.fetch_add(1, Ordering::Relaxed) < 256 {
        tracing::info!(
            frame,
            sources = n[1],
            current = n[2],
            showed_another_view = n[3],
            no_host_copy = n[4],
            other_bytes = n[7],
            host_written_published = n[5],
            not_mapped = n[6],
            failed = n[8],
            "a decoration bake's sources were not what title memory holds: brought up to date before the bake (PORTSIDE_BAKE_SOURCES=0: not)"
        );
    }
    if all[0].is_power_of_two() {
        tracing::info!(
            bakes = all[0],
            sources = all[1],
            current = all[2],
            showed_another_view = all[3],
            no_host_copy = all[4],
            other_bytes = all[7],
            host_written_published = all[5],
            not_mapped = all[6],
            failed = all[8],
            "decoration bakes' sources, since the start"
        );
    }
}

/// Free-threaded wrapper around a reusable upload-only [`HostList`] protected
/// by [`BAKE_UPLOAD`]. D3D12 command allocators, lists, and retained COM
/// resources are free-threaded when externally synchronized.
struct BakeList(HostList);
// SAFETY: accessed exclusively under `BAKE_UPLOAD`'s mutex.
unsafe impl Send for BakeList {}

/// Serializes synchronous one-shot ped/decoration bake uploads across
/// concurrent `PORTSIDE_THIN=1` recording threads and owns the reusable
/// upload-only host command list.
static BAKE_UPLOAD: std::sync::Mutex<Option<BakeList>> = std::sync::Mutex::new(None);

/// Pending descriptor publications for a synchronous bake upload pass: slots
/// stay on `neutral()` (or their previous compatible view) until the dedicated
/// upload list has finished executing on the host GPU.
struct BakeSync {
    publish: Vec<(u32, u64, u64)>,
    keep: Vec<std::sync::Arc<crate::resource::HostTexture>>,
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 7] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    "fa455c8a3c32577b",
    "d126bcae5d5d8d26",
    "fcee612943c008e0",
];

/// Geometry stages shared by every ped texture compositor / decoration bake
/// permutation (`vertex 089d6271be6650ef` fullscreen-triangle ped baker and
/// `mesh d4111a6e6ea49d91` decoration projection mesh), catching pixel-shader
/// permutations beyond `BAKE_PIXEL_SHADERS`.
const BAKE_GEOMETRY_SHADERS: [&str; 2] = ["089d6271be6650ef", "d4111a6e6ea49d91"];

/// Whether `hash` matches one of the known ped/decoration bake shader stages
/// (precomputed once per pipeline in [`crate::pipeline::host::HostPipeline::new`]).
pub(crate) fn is_bake_shader_hash(hash: &str) -> bool {
    BAKE_PIXEL_SHADERS.contains(&hash) || BAKE_GEOMETRY_SHADERS.contains(&hash)
}

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `PORTSIDE_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`PORTSIDE_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `PORTSIDE_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `PORTSIDE_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("PORTSIDE_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        _ => 1,
    })
}

/// Whether indirect clamp batches stay open across barriers and dispatches
/// unless the next execution's argument byte range was actually written on
/// the GPU since the batch opened (`PORTSIDE_INDIRECT_BATCH_EXACT=0` restores
/// legacy batch invalidation).
fn exact_batch_dirty() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("PORTSIDE_INDIRECT_BATCH_EXACT").is_none_or(|v| v != "0")
    })
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// `HostList::shadow_write_seq()` captured right before this batch opened.
    opened_at_seq: u64,
    /// Compute dispatches since, which may have written arguments
    /// (legacy fallback when `PORTSIDE_INDIRECT_BATCH_EXACT=0`).
    wrote_dispatch: bool,
    /// Graphics/mesh draws with `stores` since
    /// (legacy fallback when `PORTSIDE_INDIRECT_BATCH_EXACT=0`).
    wrote_draw: bool,
}

/// Key for [`HostList::first_use`] / [`HostList::used`] tracking whether at
/// least one full cross-list indirect clamp pre-sync barrier has run on this
/// host command list recording.
const CLAMP_SYNC_KEY: usize = usize::MAX - 0x76;

/// Whether the title's buffer copies done at their place in the list
/// (`crate::host::place`, [`State::copied_between`]) leave the next clamp's
/// wait without copies in it (`PORTSIDE_CLAMP_COPY_SYNCED=0`: they put
/// `COPY` in it, as before; on by default).
///
/// Such a copy waits for itself: `place`'s `wait_after_copy_write`
/// (`COPY -> ALL_SHADING | EXECUTE_INDIRECT | COPY`, `COPY_DEST -> SRV |
/// UAV | INDIRECT_ARGUMENT | ...`; on compute lists `COMPUTE_SHADING` in
/// place of `ALL_SHADING`) is recorded when the copy phase ends, which
/// `HostList::before_gpu_work` does ahead of the next command of any kind,
/// the clamp's dispatch among them (at once after the copy with
/// `PORTSIDE_BARRIER_BATCH=0`). So what the copy wrote is visible to the
/// clamp's reads whatever its own wait holds, and with `COPY` in it that
/// wait was never left out (only a wait for unordered-access writes
/// alone is, `HostList::request_enhanced_global`), even after a barrier
/// of the title's had waited for everything else. The bounds are those of
/// before: the clamp reads the same bytes, and its waits for shaders and
/// for the earlier clamp's budget (`COMPUTE_SHADING`, always in it) are
/// as before.
pub(crate) fn copies_synced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_CLAMP_COPY_SYNCED").is_none_or(|v| v != "0"))
}

/// Tracks GPU buffer-writing stages since the previous indirect clamp pass on
/// the current [`HostList`] so back-to-back clamp passes avoid redundant
/// full-pipeline `ALL_SHADING | COPY -> COMPUTE` global barriers.
#[derive(Clone, Copy, Debug, Default)]
struct ClampSync {
    synced_once: bool,
    /// `HostList::shadow_write_seq()` at the last clamp, moved past the
    /// writes of copies that wait for themselves ([`Self::note_synced_copy`]).
    last_shadow_seq: u64,
    dirty_sync: u32,
}

impl ClampSync {
    #[inline]
    fn note_stage_write(&mut self, sync_bits: u32) {
        self.dirty_sync |= sync_bits;
    }

    #[inline]
    fn note_copy_write(&mut self) {
        self.dirty_sync |= D3D12_BARRIER_SYNC_COPY.0 as u32;
    }

    /// A copy that waits for itself ([`copies_synced`]) moved the list's
    /// write sequence from `before` to `after`: what it wrote needs no wait
    /// of the clamp's. Only a sequence that nothing else moved since the
    /// last clamp is carried along, so a write of an untracked path before
    /// it still widens the next wait to `All`, as before.
    #[inline]
    fn note_synced_copy(&mut self, before: u64, after: u64) {
        if self.last_shadow_seq == before {
            self.last_shadow_seq = after;
        }
    }

    #[inline]
    fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline]
    fn classify(&self, list_already_clamped: bool, cur_shadow_seq: u64) -> crate::indirect::ClampPreSync {
        if !self.synced_once || !list_already_clamped {
            return crate::indirect::ClampPreSync::All;
        }
        if self.dirty_sync != 0 {
            return crate::indirect::ClampPreSync::Stages(self.dirty_sync);
        }
        if cur_shadow_seq != self.last_shadow_seq {
            // Defensive fallback if an untracked path logged a buffer write.
            return crate::indirect::ClampPreSync::All;
        }
        crate::indirect::ClampPreSync::BudgetOnly
    }

    #[inline]
    fn next_pre_sync(&self, list: &HostList) -> crate::indirect::ClampPreSync {
        self.classify(list.used(CLAMP_SYNC_KEY), list.shadow_write_seq())
    }

    #[inline]
    fn mark_clamped(&mut self, list: &HostList) {
        list.first_use(CLAMP_SYNC_KEY);
        self.synced_once = true;
        self.last_shadow_seq = list.shadow_write_seq();
        self.dirty_sync = 0;
    }
}

/// Fast synchronous check mirroring `picked::stores_picked`'s initial layout
/// guard: returns `false` if every translated stage program (`Vs|Ps|Cs|Ms`) in
/// `shader` has no `RootType::ResourceHeap` root parameter (so it can never
/// store through a computed heap view). Returns `true` conservatively if the
/// container cannot be decoded.
fn shader_has_resource_heap(shader: &crate::pipeline::Shader) -> bool {
    use portside_shader::HwStage;
    let Some(programs) = shader.programs() else {
        return true;
    };
    programs.iter().any(|program| {
        matches!(
            program.stage,
            HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
        ) && program
            .layout
            .iter()
            .any(|p| p.root == RootType::ResourceHeap)
    })
}

/// Pure predicate deciding whether a shader stage can write an untracked GPU
/// buffer address (requiring `HostList::note_unknown_buffer_write()` under
/// `exact_batch_dirty()`).
#[inline]
fn unknown_write_needed(
    pipeline_writes_uav: bool,
    stores_buffer: bool,
    uses_memory: bool,
    stores_by_address: bool,
    is_picked: bool,
    picks_state: u8,
    quarantined: bool,
) -> bool {
    if !pipeline_writes_uav || quarantined {
        return false;
    }
    if uses_memory && stores_by_address {
        return true;
    }
    stores_buffer && (is_picked || picks_state != 2)
}

/// Whether `State::bind_inner` must trigger `heap_buffers()` after walking
/// `stage.root_srvs` (for CBV Raw Twins shaders that read `ResourceHeap` via
/// `s_buffer_load` without emitting `SLOT_STRIDES`).
#[inline]
fn bindless_sweep_needed(swept_heap: bool, uses_resource_heap: bool) -> bool {
    !swept_heap && uses_resource_heap
}

/// Records conservative unknown-buffer writes for `stage` under
/// `exact_batch_dirty()`, skipping read-only pipelines (`!pipeline_writes_uav`),
/// stages without `SLOT_MEMORY` (`!stage.uses_memory`, whose `global_store`s
/// are lowered to tracked root/table UAVs), and shaders with no `ResourceHeap`
/// root parameter (resolved synchronously to `picks = 2` without queuing on
/// `portside-picked`).
fn note_unknown_writes_for_stage(
    list: &HostList,
    stage: &crate::pipeline::host::Stage,
    t: &crate::pipeline::Translated,
    pipeline_writes_uav: bool,
    quarantined: bool,
) {
    if !pipeline_writes_uav {
        return;
    }
    let exact = exact_batch_dirty();
    let picked_on = crate::picked::on();
    let mut is_picked = false;
    if t.stores && (picked_on || exact) {
        if t.picks.load(Ordering::Relaxed) == 0 && !shader_has_resource_heap(&stage.shader) {
            let _ = t
                .picks
                .compare_exchange(0, 2, Ordering::Relaxed, Ordering::Relaxed);
        }
        is_picked = crate::picked::picks(&stage.shader, &t.picks);
        if is_picked && picked_on {
            crate::picked::runs_in(list);
        }
    }
    if exact
        && unknown_write_needed(
            pipeline_writes_uav,
            t.stores,
            stage.uses_memory,
            t.stores_by_address,
            is_picked,
            t.picks.load(Ordering::Relaxed),
            quarantined,
        )
    {
        list.note_unknown_buffer_write();
    }
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

const RECENT_ARG_COPIES_CAP: usize = 8;

/// Per-[`State`] MRU ring of recently used indirect argument shadow buffers,
/// merged ahead of global [`ARGUMENT_COPIES`] when opening a batched clamp so
/// concurrent `PORTSIDE_THIN` recording threads never evict this list's active
/// argument buffers. Cleared on [`State::reset`] and preserved across
/// [`State::reset_title_keep_host`].
struct RecentArgCopies<T = std::sync::Weak<crate::shadow::Shadow>> {
    /// Most-recently-used first (`entries[0]` is newest, `entries[len - 1]` is oldest).
    entries: [Option<(u64, T)>; RECENT_ARG_COPIES_CAP],
    len: usize,
}

impl<T> Default for RecentArgCopies<T> {
    fn default() -> Self {
        Self {
            entries: [const { None }; RECENT_ARG_COPIES_CAP],
            len: 0,
        }
    }
}

impl<T> RecentArgCopies<T> {
    const CAP: usize = RECENT_ARG_COPIES_CAP;

    #[inline]
    fn front_id(&self) -> Option<u64> {
        self.entries[0].as_ref().map(|(id, _)| *id)
    }

    /// Inserts `id` at the MRU front, promoting it without duplicating if
    /// already present and evicting the least-recently-used tail when full.
    fn record(&mut self, id: u64, value: T) {
        if let Some(pos) = self.entries[..self.len]
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|(k, _)| *k == id))
        {
            self.entries[..=pos].rotate_right(1);
            self.entries[0] = Some((id, value));
            return;
        }
        if self.len < Self::CAP {
            self.entries[..=self.len].rotate_right(1);
            self.entries[0] = Some((id, value));
            self.len += 1;
        } else {
            self.entries.rotate_right(1);
            self.entries[0] = Some((id, value));
        }
    }

    /// Prunes entries for which `upgrade` returns `None`, collects live local
    /// entries (`id != first_id`) in MRU order, and appends deduplicated
    /// entries from `global` up to `limit` total entries (`batch::SOURCES - 1`).
    fn merge_with<V>(
        &mut self,
        first_id: u64,
        limit: usize,
        mut upgrade: impl FnMut(&T) -> Option<V>,
        global: impl IntoIterator<Item = (u64, V)>,
    ) -> Vec<(u64, V)> {
        let mut out = Vec::with_capacity(limit);
        let mut write = 0usize;
        for read in 0..self.len {
            let Some((id, val)) = self.entries[read].take() else {
                continue;
            };
            if let Some(live) = upgrade(&val) {
                if id != first_id && out.len() < limit {
                    out.push((id, live));
                }
                self.entries[write] = Some((id, val));
                write += 1;
            }
        }
        self.len = write;
        for (id, live) in global {
            if out.len() >= limit {
                break;
            }
            if id != first_id && !out.iter().any(|(existing, _)| *existing == id) {
                out.push((id, live));
            }
        }
        out
    }
}

impl RecentArgCopies<std::sync::Weak<crate::shadow::Shadow>> {
    /// Merges live per-[`State`] recent indirect sources ahead of global
    /// [`ARGUMENT_COPIES`] (capped dynamically at `batch::SOURCES - 1`), then
    /// records `first` at the MRU front of this list's ring.
    fn merged_with_global(
        &mut self,
        first: &std::sync::Arc<crate::shadow::Shadow>,
    ) -> Vec<(u64, ID3D12Resource)> {
        let limit = crate::indirect::batch::SOURCES.saturating_sub(1);
        let global = argument_copies(first);
        let merged = self.merge_with(
            first.id(),
            limit,
            |w| w.upgrade().map(|s| s.buffer.clone()),
            global,
        );
        self.record(first.id(), std::sync::Arc::downgrade(first));
        merged
    }
}

/// Whether `PORTSIDE_DECLARE_ONCE` deduplication is enabled (default `true`);
/// mirrors `host::declare_once` so direct-table UAV caching never skips
/// repeated `Step::GpuWrite` records when `PORTSIDE_DECLARE_ONCE=0`.
fn declare_once_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("PORTSIDE_DECLARE_ONCE").map_or(true, |v| v != "0"))
}

/// Read context passed to [`State::table_entry_recorded`].
#[derive(Clone, Copy)]
struct DirectReadCtx {
    compute: bool,
    stores: bool,
    tested_depth: usize,
}

/// Lookup key for [`DirectTableCache`]: uniquely identifies one direct
/// (non-CBV, non-snapshot) descriptor table group's binding context on a
/// [`HostList`]. Ordered with fastest-rejecting fields first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DirectTableKey {
    table: u64,
    plan_ptr: usize,
    group_idx: u16,
    slot: u8,
    /// Bit 0 = `compute`, bit 1 = `stores`.
    flags: u8,
    words_hash: u64,
    list_epoch: u64,
    gpu_epoch: u64,
    tested_depth: usize,
    heaps: [usize; 2],
    heaps_rebind: u64,
    forgot_seq: u64,
    frame: u64,
}

impl DirectTableKey {
    #[inline]
    fn compute(&self) -> bool {
        (self.flags & 1) != 0
    }
}

/// Lightweight side-effect summary captured when walking a direct
/// [`TableGroup`] on a [`DirectTableCache`] miss so subsequent cache hits
/// replay every required per-draw/per-dispatch side effect without re-walking
/// descriptors, shadows, or texture states.
#[derive(Default)]
struct DirectGroupSummary {
    /// `false` if any entry cannot be safely cached (e.g. twin texture UAV,
    /// deferred texture staging, out-of-bounds handle, or deferred slot mirror).
    cacheable: bool,
    /// Whether any SRV entry matched `tested_depth` (must OR into `*depth_read`).
    depth_read: bool,
    /// Buffer UAV write ranges `(title_address, clamped_len)` whose
    /// [`HostList::note_shadow_title_write`] must still advance `shadow_write_seq`
    /// on cache hits so `exact_batch_dirty()` stays exact.
    uav_buf_writes: Few<(u64, u64), 4>,
    /// Non-twin texture UAV title resource pointers whose
    /// [`crate::resource::note_written`] must still bump `write_gen` on hits.
    uav_tex_writes: Few<usize, 4>,
    /// Title descriptor heap indices of texture views in this group, checked
    /// via lock-free [`crate::descriptor::host::HostHeap::texture_slot_maybe_queued`]
    /// on cache hits.
    texture_slots: Few<u32, 4>,
}

struct DirectTableSlot {
    key: DirectTableKey,
    summary: DirectGroupSummary,
}

/// Small per-[`State`] cache of recently validated direct (non-CBV) descriptor
/// table groups in [`State::tables`], killing redundant per-dispatch descriptor
/// walks on static tables (e.g. skinning `s0` across ~200 consecutive dispatches).
#[derive(Default)]
struct DirectTableCache {
    entries: Vec<DirectTableSlot>,
    next: usize,
}

impl DirectTableCache {
    const CAP: usize = 8;

    #[inline]
    fn clear(&mut self) {
        self.entries.clear();
        self.next = 0;
    }

    #[inline]
    fn invalidate_slot(&mut self, compute: bool, slot: u8) {
        if self.entries.is_empty() {
            return;
        }
        self.entries
            .retain(|e| !(e.key.compute() == compute && e.key.slot == slot));
        if self.next >= self.entries.len() {
            self.next = 0;
        }
    }

    #[inline]
    fn find(&self, key: &DirectTableKey) -> Option<&DirectGroupSummary> {
        self.entries
            .iter()
            .find(|e| e.key == *key)
            .map(|e| &e.summary)
    }

    fn insert(&mut self, key: DirectTableKey, summary: DirectGroupSummary) {
        if let Some(existing) = self.entries.iter_mut().find(|e| {
            e.key.plan_ptr == key.plan_ptr
                && e.key.group_idx == key.group_idx
                && e.key.slot == key.slot
                && e.key.compute() == key.compute()
        }) {
            existing.key = key;
            existing.summary = summary;
            return;
        }
        if self.entries.len() < Self::CAP {
            self.entries.push(DirectTableSlot { key, summary });
        } else {
            let idx = self.next % Self::CAP;
            self.entries[idx] = DirectTableSlot { key, summary };
            self.next = (idx + 1) % Self::CAP;
        }
    }
}

/// Cached root-parameter values bound on the host command list for one
/// pipeline side (graphics or compute). Invalidated whenever the side's host
/// root signature changes, on `replay`/`reset`, or whenever a
/// multi-argument `ExecuteIndirect` joins (D3D12 resets root state after
/// executing a command signature that modifies root arguments).
#[derive(Clone)]
struct RootArgCache {
    valid: bool,
    /// Cached GPU VA or GPU descriptor table `ptr` per root parameter index (`0..64`).
    param_u64: [u64; 64],
    /// Bitmask of root parameter indices populated in `param_u64` since last invalidation.
    param_set: u64,
    /// Cached root 32-bit constants per pipeline stage (`0..2`): `(param, dwords, values)`.
    constants: [(u32, u32, [u32; 64]); 2],
    /// Bitmask of stages (`0..2`) populated in `constants` since last invalidation.
    constants_set: u8,
}

impl Default for RootArgCache {
    fn default() -> Self {
        Self {
            valid: false,
            param_u64: [0; 64],
            param_set: 0,
            constants: [(u32::MAX, 0, [0; 64]); 2],
            constants_set: 0,
        }
    }
}

impl RootArgCache {
    #[inline]
    fn invalidate(&mut self) {
        self.valid = false;
        self.param_set = 0;
        self.constants_set = 0;
    }

    /// Returns `true` if the value changed and the D3D12 root setter must be emitted.
    #[inline]
    fn needs_u64(&mut self, param: u32, value: u64) -> bool {
        if !bind_cache() || !self.valid || param >= 64 {
            return true;
        }
        let bit = 1u64 << param;
        let idx = param as usize;
        if (self.param_set & bit) != 0 && self.param_u64[idx] == value {
            return false;
        }
        self.param_set |= bit;
        self.param_u64[idx] = value;
        true
    }

    /// Returns `true` if the constants changed and `Set*Root32BitConstants` must be emitted.
    #[inline]
    fn needs_constants(&mut self, stage_idx: usize, param: u32, values: &[u32]) -> bool {
        if !bind_cache() || !self.valid || stage_idx >= 2 || values.len() > 64 {
            return true;
        }
        let bit = 1u8 << stage_idx;
        let slot = &mut self.constants[stage_idx];
        let len = values.len() as u32;
        if (self.constants_set & bit) != 0
            && slot.0 == param
            && slot.1 == len
            && slot.2[..values.len()] == *values
        {
            return false;
        }
        self.constants_set |= bit;
        slot.0 = param;
        slot.1 = len;
        slot.2[..values.len()].copy_from_slice(values);
        true
    }
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// Cached resolved `(title_pipeline_ptr, host_pipeline)` invalidated on
    /// [`State::set_pipeline`], [`State::reset`], and [`State::tables_done`].
    cached_pipeline: Option<(usize, &'static HostPipeline)>,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    /// Cached resolved [`HostHeap`] pointers for `self.heaps[0..2]` (populated
    /// lazily on first `Some` from `Heap::host()`).
    cached_host_heaps: [std::cell::Cell<Option<&'static crate::descriptor::host::HostHeap>>; 2],
    /// Verified high-water handle (`heap.start..=hi` guaranteed in-bounds) for
    /// `self.heaps[0..2]` (`0` = unpopulated).
    heap_hi: [std::cell::Cell<u64>; 2],
    /// 1-entry inline cache `(handle, heap_idx)` for [`State::heap_of`].
    heap_of_cache: std::cell::Cell<Option<(u64, u8)>>,
    /// Set by [`State::bind_inner`] when a graphics draw with `DEPTH_READ`
    /// reads the bound depth target as an SRV; consumed immediately by
    /// [`State::prepare_for_pipeline_payload`].
    tested_depth_read: bool,
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    /// Cached structural check: `targets.len() >= 4` and target 0 is square `>= 512x512`.
    targets_square_512: bool,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// Subresources touched by the currently bound DSV (`None` = `TwinSubresources::All`).
    depth_subresources: Option<crate::resource::TwinSubresources>,
    /// Cached `(list_ptr, list.epoch(), depth_wanted)` at which current targets & depth
    /// were already transitioned and marked written.
    targets_prepared: Option<(usize, u64, u32)>,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<TargetSet>,
    /// Cached `targets_square_512` result corresponding to `host_targets` so
    /// coalesced lists hitting the `host_targets` bind cache restore it in O(1).
    host_targets_square_512: bool,
    /// Fixed-function state currently set on the host list, mirrored for
    /// redundant-setter deduplication when [`bind_cache`] is enabled. Cleared
    /// in [`State::replay`] and [`State::reset`].
    host_topology: Option<u32>,
    host_viewports: Option<Vec<[u32; 6]>>,
    host_scissors: Option<Vec<RECT>>,
    host_blend: Option<[u32; 4]>,
    host_stencil: Option<u32>,
    host_depth_bounds: Option<[u32; 2]>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// Tracks buffer-writing pipeline stages since the previous indirect clamp
    /// pass on the current host list.
    clamp_sync: ClampSync,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// The tables whose constant buffers the last [`Self::tables`] made
    /// apart (`USER_TABLE_CBV`): root parameter, view-heap index of the
    /// first.
    cbv_apart: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    /// Per-side cached root arguments (`[0]` graphics, `[1]` compute).
    root_cache: [RootArgCache; 2],
    /// Per-slot cached vertex buffer views & epoch validity.
    vb_clean_mask: u32,
    vb_bound_epoch: u64,
    vb_bound_list: usize,
    bound_vb: [Option<D3D12_VERTEX_BUFFER_VIEW>; 32],
    /// Cached index buffer view & epoch validity.
    ib_clean: bool,
    ib_bound_epoch: u64,
    ib_bound_list: usize,
    bound_ib: Option<D3D12_INDEX_BUFFER_VIEW>,
    host_heaps: [usize; 2],
    /// Actual resolved COM raw pointers `[view_raw, sampler_raw]` currently
    /// bound on the host D3D12 command list via `SetDescriptorHeaps`.
    host_bound_heaps: [usize; 2],
    host_heaps_set: bool,
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Recently validated direct (non-CBV) descriptor table groups on this list.
    direct_table_cache: DirectTableCache,
    /// Per-list MRU ring of recently used indirect argument shadow buffers,
    /// merged ahead of global [`ARGUMENT_COPIES`] on batch open (kept across
    /// [`State::reset_title_keep_host`], cleared on [`State::reset`]).
    recent_arg_copies: RecentArgCopies,
    /// The dynamic slots the list holds: title heap, host heap id, first,
    /// count; given back when the list has run, is reset or released.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// Per-list 128-slot bump slab carved from [`HostHeap::dynamic`] to
    /// amortize dynamic-heap lock acquisitions: `(title_heap_ptr, host_id,
    /// next_slot, remaining)`. Unused tail slots are returned on `Close`/`Reset`.
    dynamic_slab: (usize, u64, u32, u32),
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
    /// See [`State::rebinds`].
    rebinds: crate::indirect::merge::Rebinds,
    /// Diagnostics: the dynamic slots counted in [`SENT_HELD`] for this
    /// list since its submission ([`State::sent`]).
    #[cfg(feature = "diagnostics")]
    sent_slots: u64,
}

/// Diagnostics: the dynamic slots held by lists the title has submitted
/// and that have not run yet (or wait in a queue), to tell at a lost table
/// whether the pool is held by submitted lists or by lists still recorded.
#[cfg(feature = "diagnostics")]
pub(crate) static SENT_HELD: AtomicU64 = AtomicU64::new(0);

impl Drop for State {
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        SENT_HELD.fetch_sub(std::mem::take(&mut self.sent_slots), Ordering::Relaxed);
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_many(&self.dynamic);
        }
    }
}

impl State {
    /// Diagnostics: the list was submitted; its slots count in [`SENT_HELD`]
    /// until they are given back.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn sent(&mut self) {
        let held: u64 = self.dynamic.iter().map(|e| u64::from(e.3)).sum();
        let before = std::mem::replace(&mut self.sent_slots, held);
        SENT_HELD.fetch_add(held, Ordering::Relaxed);
        SENT_HELD.fetch_sub(before, Ordering::Relaxed);
    }

    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        #[cfg(feature = "diagnostics")]
        SENT_HELD.fetch_sub(std::mem::take(&mut self.sent_slots), Ordering::Relaxed);
        self.cached_pipeline = None;
        self.invalidate_heap_cache();
        self.direct_table_cache.clear();
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_many(&self.dynamic);
            self.dynamic.clear();
        }
        self.dynamic_slab = (0, 0, 0, 0);
        self.fresh_tables.clear();
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`PORTSIDE_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("PORTSIDE_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`PORTSIDE_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("PORTSIDE_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `PORTSIDE_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("PORTSIDE_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// Cached per-list bounded root view: `(heap_slot_index, view_bias_0_15, shadow)`.
type RootSlot = (u32, u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Stack-resident table of resolved SM 6.6 `ResourceDescriptorHeap` root views
/// (`USER_ROOT_SRV` / `USER_ROOT_UAV`) for one stage during bind or multi-arg
/// payload preparation.
struct ResolvedHeapViews {
    entries: [(u8, bool, u32, u32); 8],
    len: usize,
    extra: Vec<(u8, bool, u32, u32)>,
}

impl Default for ResolvedHeapViews {
    fn default() -> Self {
        Self {
            entries: [(0, false, 0, 0); 8],
            len: 0,
            extra: Vec::new(),
        }
    }
}

impl ResolvedHeapViews {
    fn push(&mut self, slot: u8, is_uav: bool, index: u32, bias: u32) {
        if self.len < self.entries.len() {
            self.entries[self.len] = (slot, is_uav, index, bias);
            self.len += 1;
        } else {
            self.extra.push((slot, is_uav, index, bias));
        }
    }

    fn index(&self, slot: u8, is_uav: bool) -> Option<u32> {
        self.entries[..self.len]
            .iter()
            .chain(&self.extra)
            .find(|&&(s, u, _, _)| s == slot && u == is_uav)
            .map(|&(_, _, idx, _)| idx)
    }

    fn bias(&self, slot: u8) -> Option<u32> {
        self.entries[..self.len]
            .iter()
            .chain(&self.extra)
            .find(|&&(s, _, _, _)| s == slot)
            .map(|&(_, _, _, b)| b)
    }
}

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `PORTSIDE_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
/// Explicit `descriptor::forget` invalidation ensures released buffer resources
/// are evicted immediately rather than waiting a full round.
const HEAP_ROUND: u64 = 64;

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every [`HEAP_ROUND`]-th (`PORTSIDE_HEAP_SPREAD=0`:
/// all of them at every [`HEAP_ROUND`]-th pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// The host copy and range the buffer view of each of a heap's slots reads
/// (legacy helper retained for benchmark/unit tests).
#[cfg(test)]
#[derive(Default)]
struct HeapRanges<T>(Vec<Option<(T, u64, u64)>>);

/// Identity key of a host buffer copy for incremental span aggregation.
trait SpanKey {
    fn span_key(&self) -> usize;
}

impl SpanKey for std::sync::Arc<crate::shadow::Shadow> {
    #[inline]
    fn span_key(&self) -> usize {
        std::sync::Arc::as_ptr(self) as usize
    }
}

#[cfg(test)]
impl SpanKey for std::sync::Arc<u64> {
    #[inline]
    fn span_key(&self) -> usize {
        std::sync::Arc::as_ptr(self) as usize
    }
}

struct SlotSpan<T> {
    copy: T,
    from: u64,
    to: u64,
    /// Position inside `CopySpan::slots` for O(1) swap-remove.
    copy_pos: u32,
    /// Title resource pointer (`View::Shader(r, _)` / `View::Unordered(r, _, _)`),
    /// or `0` for placed views.
    resource: usize,
}

struct CopySpan<T> {
    copy: T,
    from: u64,
    to: u64,
    /// Set when a slot that may have defined `from` or `to` was removed or
    /// replaced, deferring an O(slots_of_this_copy) min/max recompute.
    dirty: bool,
    slots: Vec<u32>,
}

/// Incrementally maintained per-copy `[from, to)` span table for
/// [`heap_buffer_pass`]: updates only slots modified since the last pass
/// instead of rebuilding a `ByCopy` HashMap over all ~83,000 slots every frame.
struct IncrementalSpans<T> {
    slots: Vec<Option<SlotSpan<T>>>,
    spans: crate::host::ByCopy<CopySpan<T>>,
    by_resource: std::collections::HashMap<
        usize,
        Vec<u32>,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    views: u32,
}

impl<T> Default for IncrementalSpans<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            spans: Default::default(),
            by_resource: Default::default(),
            views: 0,
        }
    }
}

impl<T: Clone + SpanKey> IncrementalSpans<T> {
    fn clear(&mut self) {
        self.slots.clear();
        self.spans.clear();
        self.by_resource.clear();
        self.views = 0;
    }

    fn remove_slot(&mut self, slot: u32) {
        let idx = slot as usize;
        let Some(old) = self.slots.get_mut(idx).and_then(Option::take) else {
            return;
        };
        self.views -= 1;
        let old_key = old.copy.span_key();
        if let Some(span) = self.spans.get_mut(&old_key) {
            let pos = old.copy_pos as usize;
            span.slots.swap_remove(pos);
            if let Some(&moved_slot) = span.slots.get(pos)
                && let Some(moved) = self.slots.get_mut(moved_slot as usize).and_then(Option::as_mut)
            {
                moved.copy_pos = pos as u32;
            }
            if span.slots.is_empty() {
                self.spans.remove(&old_key);
            } else if old.from == span.from || old.to == span.to {
                span.dirty = true;
            }
        }
        if old.resource != 0
            && let std::collections::hash_map::Entry::Occupied(mut e) =
                self.by_resource.entry(old.resource)
        {
            let list = e.get_mut();
            if let Some(p) = list.iter().position(|&s| s == slot) {
                list.swap_remove(p);
            }
            if list.is_empty() {
                e.remove();
            }
        }
    }

    fn set(&mut self, slot: u32, next: Option<(T, u64, u64, usize)>) {
        let Some((copy, from, to, resource)) = next else {
            self.remove_slot(slot);
            return;
        };
        let idx = slot as usize;
        let new_key = copy.span_key();
        // O(1) fast path for unchanged re-checked slots (vast majority of `heap_spread`).
        if let Some(Some(cur)) = self.slots.get(idx)
            && cur.copy.span_key() == new_key
            && cur.from == from
            && cur.to == to
            && cur.resource == resource
        {
            return;
        }
        self.remove_slot(slot);
        if idx >= self.slots.len() {
            self.slots.resize_with(idx + 1, || None);
        }
        let copy_pos = match self.spans.entry(new_key) {
            std::collections::hash_map::Entry::Occupied(e) => {
                let span = e.into_mut();
                let pos = span.slots.len() as u32;
                span.slots.push(slot);
                if !span.dirty {
                    span.from = span.from.min(from);
                    span.to = span.to.max(to);
                }
                pos
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(CopySpan {
                    copy: copy.clone(),
                    from,
                    to,
                    dirty: false,
                    slots: vec![slot],
                });
                0
            }
        };
        if resource != 0 {
            self.by_resource.entry(resource).or_default().push(slot);
        }
        self.slots[idx] = Some(SlotSpan { copy, from, to, copy_pos, resource });
        self.views += 1;
    }

    /// Removes any tracked slot in `part` (`slot % parts == part`) that is no
    /// longer in the sorted live list `live_sorted`, while preserving live
    /// slots in place so unchanged `heap_spread` slots hit the O(1) fast path.
    fn prune_part_absent(&mut self, part: u32, parts: u32, live_sorted: &[u32]) {
        let mut live_idx = 0usize;
        let mut slot = part as usize;
        let len = self.slots.len();
        let step = parts as usize;
        while slot < len {
            if self.slots[slot].is_some() {
                let s = slot as u32;
                while live_idx < live_sorted.len() && live_sorted[live_idx] < s {
                    live_idx += 1;
                }
                if live_sorted.get(live_idx) != Some(&s) {
                    self.remove_slot(s);
                }
            }
            slot += step;
        }
    }

    /// Collects and evicts all tracked slots naming released `resource`.
    fn forget_resource(&mut self, resource: usize, out: &mut Vec<u32>) {
        if let Some(slots) = self.by_resource.remove(&resource) {
            for slot in slots {
                self.remove_slot(slot);
                out.push(slot);
            }
        }
    }

    /// Recomputes `(from, to)` ONLY for copies whose boundary slot changed.
    fn resolve_dirty(&mut self) {
        for span in self.spans.values_mut() {
            if span.dirty {
                let mut lo = u64::MAX;
                let mut hi = 0u64;
                for &slot in &span.slots {
                    if let Some(entry) = self.slots.get(slot as usize).and_then(Option::as_ref) {
                        lo = lo.min(entry.from);
                        hi = hi.max(entry.to);
                    }
                }
                span.from = lo;
                span.to = hi;
                span.dirty = false;
            }
        }
    }
}

/// Descriptor-derived references belong to the heap that produced them.
#[derive(Default)]
pub(crate) struct BufferSweep {
    passes: u64,
    ranges: IncrementalSpans<std::sync::Arc<crate::shadow::Shadow>>,
    /// Last observed `descriptor::forgot_seq()` sequence number.
    forgot_seq: u64,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64)>,
}

#[cfg(test)]
impl<T> HeapRanges<T> {
    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let slot = slot as usize;
        if range.is_none() && slot >= self.0.len() {
            return;
        }
        if slot >= self.0.len() {
            self.0.resize_with(slot + 1, || None);
        }
        self.0[slot] = range;
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    fn forget_part(&mut self, part: u32, parts: u32) {
        self.0.iter_mut().skip(part as usize).step_by(parts as usize).for_each(|r| *r = None);
    }

    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.0.iter().flatten()
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges};

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges(Vec::new());
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.0[slot as usize].is_none(), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges(Vec::new()));
        for slot in 0..72_000u32 {
            let copy = &copies[slot as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(slot, Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)));
        }
        fn join<S: std::hash::BuildHasher + Default>(ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(&mut slots.ranges())),
        );
    }

    /// Incremental `ByCopy` span maintenance matches a full scan across
    /// inserts, unchanged updates, expands, boundary/non-boundary removals,
    /// last-slot removals, and explicit `forget_resource` evictions.
    #[test]
    fn incremental_spans_matches_full_rebuild() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..16u64).map(Arc::new).collect();
        let mut inc: super::IncrementalSpans<Arc<u64>> = super::IncrementalSpans::default();
        let mut oracle: HashMap<u32, (Arc<u64>, u64, u64, usize)> = HashMap::new();
        let check = |inc: &mut super::IncrementalSpans<Arc<u64>>,
                     oracle: &HashMap<u32, (Arc<u64>, u64, u64, usize)>| {
            inc.resolve_dirty();
            assert_eq!(inc.views as usize, oracle.len());
            let mut expected: HashMap<usize, (u64, u64)> = HashMap::new();
            for (c, from, to, _) in oracle.values() {
                let k = Arc::as_ptr(c) as usize;
                let e = expected.entry(k).or_insert((*from, *to));
                e.0 = e.0.min(*from);
                e.1 = e.1.max(*to);
            }
            assert_eq!(inc.spans.len(), expected.len());
            for (k, (ef, et)) in expected {
                let got = inc.spans.get(&k).expect("missing copy");
                assert_eq!((got.from, got.to), (ef, et));
                assert!(!got.dirty);
            }
        };
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as u32
        };
        for step in 0..2000u32 {
            let slot = next() % 256;
            if step % 17 == 0 {
                let res = 0x1000 + (next() % 8) as usize;
                let mut evicted = Vec::new();
                inc.forget_resource(res, &mut evicted);
                oracle.retain(|_, v| v.3 != res);
            } else if next() % 3 == 0 {
                inc.set(slot, None);
                oracle.remove(&slot);
            } else {
                let copy = copies[(next() % 16) as usize].clone();
                let from = u64::from(next() % 1000);
                let to = from + 1 + u64::from(next() % 500);
                let res = if next() % 2 == 0 { 0 } else { 0x1000 + (next() % 8) as usize };
                inc.set(slot, Some((copy.clone(), from, to, res)));
                oracle.insert(slot, (copy, from, to, res));
            }
            if step % 25 == 0 {
                check(&mut inc, &oracle);
            }
        }
        // Exercise `prune_part_absent` across a spread part.
        let part = 3u32;
        let parts = HEAP_ROUND as u32;
        let live: Vec<u32> = oracle
            .keys()
            .copied()
            .filter(|s| s % parts == part && *s % 2 == 0)
            .collect();
        let mut live_sorted = live;
        live_sorted.sort_unstable();
        inc.prune_part_absent(part, parts, &live_sorted);
        oracle.retain(|s, _| s % parts != part || live_sorted.binary_search(s).is_ok());
        check(&mut inc, &oracle);
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
thread_local! {
    /// Why the last draw on this thread could not be prepared ([`note_failed`]).
    static FAILED: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") };
}

/// Notes why a draw's preparation fails (diagnostics: named where an
/// indirect draw is dropped for it; outdoors some 50 a frame were, as
/// "prepare failed", 4 Dec).
#[cfg(feature = "diagnostics")]
fn note_failed(why: &'static str) {
    FAILED.with(|f| f.set(why));
}

#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
fn note_failed(_: &'static str) {}

/// [`note_failed`]'s last reason on this thread, taken.
/// Counts a table made afresh that another list made earlier in this frame
/// or in the last (diagnostics: what sharing tables between lists could save).
#[cfg(feature = "diagnostics")]
fn note_table_made(key: (u64, u32, u64)) {
    type Seen = std::collections::HashSet<(u64, u32, u64)>;
    static SEEN: std::sync::Mutex<(u64, Option<Seen>, Option<Seen>)> = std::sync::Mutex::new((0, None, None));
    let frame = crate::frame::current();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let (at, cur, prev) = &mut *seen;
    if *at != frame {
        *prev = if *at + 1 == frame { cur.take() } else { None };
        *cur = Some(Seen::default());
        *at = frame;
    }
    if prev.as_ref().is_some_and(|p| p.contains(&key)) {
        crate::copystat::add(crate::copystat::C::TablesLastFrame, 1);
    }
    if !cur.get_or_insert_with(Seen::default).insert(key) {
        crate::copystat::add(crate::copystat::C::TablesSameFrame, 1);
    }
}

#[cfg(feature = "diagnostics")]
fn take_failed() -> &'static str {
    match FAILED.with(|f| f.replace("")) {
        "" => "not named",
        why => why,
    }
}

/// Slots held back for room shown blurred instead (a host copy with fewer
/// levels, or one of the texture's smallest levels made for them:
/// `crate::resource::held_blur`), since the start.
pub(crate) static HEAP_TEXTURES_BLURRED: AtomicU64 = AtomicU64::new(0);

/// For a slot held back for room (`crate::resource::held_blur`): the title
/// texture its view shows (made for a placed one, as the slot's making
/// would), and the first level the view shows.
#[cfg(windows)]
fn blur_texture(view: Option<&View>) -> Option<(This, u32)> {
    const BUFFER: u32 = 1;
    match view? {
        View::Placed(false, resource, desc) if resource[0] != BUFFER => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            Some((crate::resource::texture_at(address, resource)?, crate::resource::first_mip(desc)))
        }
        &View::Shader(object, _) => Some((object as This, 0)),
        _ => None,
    }
}

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`PORTSIDE_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`PORTSIDE_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`PORTSIDE_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, the frames the oldest due one has waited, and those
/// uploaded whole that wait for a look again.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Microseconds the pass over textures picked by index spent, since the
/// last 5-second line, on: looks again at slots uploaded whole (a
/// fingerprint of 48 KiB), asking how much of a texture's memory is mapped,
/// asking whether a host copy holds what memory holds (a digest of all of
/// it), staging uploads (`readable`); the passes in all; making host copies
/// (`resource::host_resource`: creation, residency); and making the slots'
/// views (`mirror`, the placed texture's resource). In the first runs with
/// the line (2026-11-26 16:52) the first four were a third of the passes'
/// time. The pass stops at `PORTSIDE_TEXTURE_STAGE_MS` (16 in
/// the launcher), and in play it ran 18-20 ms a frame for about 20
/// textures: these say what took the time.
/// In nanoseconds: in microseconds each call lost what it took below the
/// next whole one, and a slot asks five or six such short questions.
pub(crate) static HEAP_TEXTURE_NANOS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// `f`'s result, its time added to [`HEAP_TEXTURE_NANOS`]' place `slot`.
fn timed<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_NANOS[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Nanoseconds of the pass over textures picked by index outside the parts
/// of [`HEAP_TEXTURE_NANOS`], since the last 5-second line (2026-11-26 in a
/// cutscene: 846 of 1,408 ms were none of those): telling the queue what
/// came of each slot (`TextureQueue`, its lock included); reading the slots'
/// records (the view a slot holds, what its host slot was made from);
/// fingerprints made after an upload or a look that found the host copy
/// the same (for the looks again, `RECHECK_FRAMES`); handing first uploads
/// to the copy queue ahead (`texture::ahead`: the staging buffer is made
/// here); slots shown after their upload, flipped, or made at once; asking
/// whether a staged texture's memory is all there (`texture::staged`); the
/// other checks of an upload (the device, the staging map, the commit
/// reserve); and the pass's work before its loop over the slots (not in
/// [`HEAP_TEXTURE_NANOS`]' place 4: what was due made due, the slots due
/// found and ordered, the flips and remade views of earlier uploads).
pub(crate) static HEAP_TEXTURE_REST: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// `f`'s result, its time added to [`HEAP_TEXTURE_REST`]' place `slot`.
fn rest<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_REST[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Slots the pass took up since the last 5-second line, and what came of
/// them: looked at again after an upload and found unchanged; memory not
/// mapped; no more of it mapped than at its upload in part; nothing to
/// bring up to date (a texture the host writes, no texture); held back for
/// want of room on the card; the host copy held those bytes; uploaded by
/// the copy queue ahead; uploaded in the pass's list; read through tables
/// (the draws upload it). Places: [`slot_outcome`].
pub(crate) static HEAP_TEXTURE_SLOTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
/// Places of [`HEAP_TEXTURE_SLOTS`].
mod slot_outcome {
    pub(super) const TAKEN: usize = 0;
    pub(super) const UNCHANGED: usize = 1;
    pub(super) const AWAY: usize = 2;
    pub(super) const NO_MORE: usize = 3;
    pub(super) const NOTHING: usize = 4;
    pub(super) const HELD: usize = 5;
    pub(super) const SAME: usize = 6;
    pub(super) const AHEAD: usize = 7;
    pub(super) const LISTED: usize = 8;
    pub(super) const TABLED: usize = 9;
}

fn outcome(which: usize) {
    HEAP_TEXTURE_SLOTS[which].fetch_add(1, Ordering::Relaxed);
}

/// Whether the pass over textures picked by index tells the queue what came
/// of its slots a batch at a time ([`Tells`]), and takes what the queue
/// knows of a slot looked at again with the slots due
/// (`HostHeap::texture_slots_due_known`; `PORTSIDE_QUEUE_BATCH=0`: each told
/// and asked at its turn, a take of the queue's lock each, as before).
fn queue_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_QUEUE_BATCH").is_none_or(|v| v != "0"))
}

/// What the pass over textures picked by index found of its slots, told to
/// the queue [`Tells::BATCH`] slots at a time and when the pass ends
/// (`HostHeap::texture_slots_told`): a take of the queue's lock for a batch,
/// where each slot took it once or twice (90,000-250,000 slots in 5 s of a
/// cutscene, coolfox-20261126-233017, while the recording threads took it for
/// every record they made). A slot's entry is told of after a few more slots'
/// work, as it would be if the pass's thread had been held up for that long;
/// the queue drops what is told of a write that is not the one it holds
/// (`TextureQueue::same`), as before. With [`queue_batch`] off, each at once.
struct Tells<'a> {
    host: &'a crate::descriptor::host::HostHeap,
    told: Vec<(u32, u64, u64, crate::descriptor::host::Told)>,
    /// For the slot in hand, shown blurred while held back for room
    /// (`crate::resource::held_blur`): whatever came of it, it is due again
    /// from this frame, or once the card has room.
    hold: Option<u64>,
}

impl Tells<'_> {
    /// Batched slots told per flush into the 16-sharded `TextureQueue`
    /// (grouped by shard so each touched shard lock is acquired at most once).
    const BATCH: usize = 64;

    fn tell(&mut self, index: u32, write: u64, what: crate::descriptor::host::Told) {
        use crate::descriptor::host::Told;
        let what = match (self.hold, what) {
            (Some(due), Told::Done(_) | Told::Recheck(..) | Told::Later(..)) => Told::Held(due),
            (_, what) => what,
        };
        let host = self.host;
        if !queue_batch() {
            rest(0, || match what {
                Told::Done(again) => host.texture_slot_done(index, write, again),
                Told::Recheck(due, at, print, looks, uploaded) => {
                    host.texture_slot_recheck(index, write, due, at, print, looks, uploaded);
                }
                Told::Later(frame, most) => host.texture_slot_later(index, write, frame, most),
                Told::Held(due) => host.texture_slot_held(index, write, due),
            });
            return;
        }
        self.told.push((index, write, crate::frame::current(), what));
        if self.told.len() >= Self::BATCH {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if !self.told.is_empty() {
            let host = self.host;
            rest(0, || host.texture_slots_told(&mut self.told));
        }
    }
}

impl Drop for Tells<'_> {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Of [`HEAP_TEXTURE_REST`]' place 4 (slots shown after their upload,
/// flipped or made at once), since the last 5-second line: nanoseconds and
/// calls of slots made at once (`HostHeap::mirror` by the pass), of slots
/// shown after their upload (`texture_slot_show_after`), and of slots
/// flipped (`texture_slot_flip`, or made at once as they show an earlier
/// view of the same texture): [ns made, ns after, ns flipped, made, after,
/// flipped].
pub(crate) static HEAP_TEXTURE_SHOWN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `f`'s result, its time added to [`HEAP_TEXTURE_REST`]' place 4 and to
/// [`HEAP_TEXTURE_SHOWN`]' place `which`.
fn shown<T>(which: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    let ns = started.elapsed().as_nanos() as u64;
    HEAP_TEXTURE_REST[4].fetch_add(ns, Ordering::Relaxed);
    HEAP_TEXTURE_SHOWN[which].fetch_add(ns, Ordering::Relaxed);
    HEAP_TEXTURE_SHOWN[3 + which].fetch_add(1, Ordering::Relaxed);
    out
}

/// Of the slots the pass found nothing to bring up to date for
/// ([`slot_outcome::NOTHING`]), since the last 5-second line: views of a
/// texture object the host renders to or writes (the queue held them for
/// nothing: a host texture is never uploaded); slots with no texture view
/// or no texture the host can make; slots whose host texture is the host's
/// own (a target, depth or unordered access texture placed in title
/// memory); and of all these, the ones the pass made at once.
pub(crate) static HEAP_TEXTURE_NOTHING: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Of [`HEAP_TEXTURE_REST`]' place 7 (the passes' work before their loops),
/// since the last 5-second line, in nanoseconds: slots made due (room on the
/// card again, memory mapped, unmapped or written, levels waiting); views
/// made again and slots flipped after earlier uploads; the slots due taken
/// from the queue and ordered. (The rest of it: budgets, counts, the card
/// accounting line.)
pub(crate) static HEAP_TEXTURE_BEFORE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `f`'s result, its time added to [`HEAP_TEXTURE_BEFORE`]' place `slot`.
fn before<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_BEFORE[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Passes since the last 5-second line by kind (the frame's, from
/// [`State::heap_buffers`]; the early one at a frame's first draw; before a
/// bake draw), their loops' nanoseconds by kind, and the passes that stopped
/// at their time and at their bytes.
pub(crate) static HEAP_TEXTURE_PASSES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// Stack-resident set of bound render targets (D3D12 max 8) and optional depth target.
#[derive(Clone, Copy, PartialEq, Eq)]
struct TargetSet {
    rtvs: [TargetKey; 8],
    count: u8,
    dsv: Option<TargetKey>,
}

impl TargetSet {
    const EMPTY: Self = Self {
        rtvs: [(0, (0, [0; 7])); 8],
        count: 0,
        dsv: None,
    };

    #[inline]
    fn is_empty(&self) -> bool {
        self.count == 0 && self.dsv.is_none()
    }
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `PORTSIDE_ROOT_VIEW_MB` sets a limit again.)
fn root_view_biased(list: &HostList, address: u64, srv: bool, biased: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("PORTSIDE_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let mut gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        if biased {
            // SAFETY: a live buffer.
            let base = unsafe { shadow.buffer.GetGPUVirtualAddress() };
            gpu -= (gpu - base) & 15;
        }
        #[cfg(feature = "diagnostics")]
        crate::book::root(gpu, len);
        return Some(gpu);
    }
    list.fill_scratch(address as *const u8, len)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// Sets root argument `slot`: whether that changed it.
fn set(roots: &mut Vec<Root>, slot: u32, root: Root) -> bool {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    let changed = roots[slot] != root;
    roots[slot] = root;
    changed
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    // The title's writes left to the slots' locks (`PORTSIDE_MIRROR_OWE=1`)
    // are among the buffer views before they are looked at.
    host.settle_owed();
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view reads,
    // plus an incrementally maintained per-copy `[from, to)` table (`ByCopy`).
    // Only slots modified since the last pass, explicitly forgotten resources,
    // and 1/HEAP_ROUND of slots under `heap_spread` are re-checked each pass.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let BufferSweep { passes, ranges, forgot_seq, unwatched } = &mut *kept;
    let changed = host.buffer_changes();
    let cur_forgot = crate::descriptor::forgot_seq();
    let mut forgot_slots: Vec<u32> = Vec::new();
    let mut forgot_overflow = false;
    if *passes > 0 && cur_forgot != *forgot_seq {
        match crate::descriptor::forgot_since(*forgot_seq) {
            Some((latest, resources)) => {
                *forgot_seq = latest;
                for res in resources {
                    ranges.forget_resource(res, &mut forgot_slots);
                }
            }
            None => {
                *forgot_seq = cur_forgot;
                forgot_overflow = true;
            }
        }
    }
    let all = *passes == 0 || forgot_overflow || (*passes % HEAP_ROUND == 0 && !heap_spread());
    let slots = if all {
        *forgot_seq = cur_forgot;
        ranges.clear();
        host.buffer_slots()
    } else if heap_spread() {
        // The written ones, explicitly invalidated resource slots, and this pass's 1/64th part.
        let (part, parts) = ((*passes % HEAP_ROUND) as u32, HEAP_ROUND as u32);
        let mut slots = host.buffer_slots_of(part, parts);
        ranges.prune_part_absent(part, parts, &slots);
        slots.extend(changed);
        slots.extend(forgot_slots);
        slots.sort_unstable();
        slots.dedup();
        slots
    } else {
        let mut slots = changed;
        if !forgot_slots.is_empty() {
            slots.extend(forgot_slots);
            slots.sort_unstable();
            slots.dedup();
        }
        slots
    };
    *passes += 1;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    // What a slot of the title's shows: its copy, range, resource pointer, and
    // whether it is an unordered view.
    let look = |index: u32| {
        // A draw's table's: the draw brings what it reads up to date.
        if host.copied_tabled(index, frame) {
            return None;
        }
        let view = host.mirror(index, heap.handle(index)?, true)?;
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let resource = match view {
            View::Shader(r, _) | View::Unordered(r, _, _) => r,
            _ => 0,
        };
        let written = crate::picked::on() && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len, resource), written))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
    let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
    crate::land::each_view(false, parts.len(), &|n| {
        let looked: Vec<_> = parts[n].iter().map(|&index| (index, look(index))).collect();
        // (After each piece while the device lives: a cheap query.)
        if alive
            && let Some(why) = crate::descriptor::host::device_removed()
            && !GONE.swap(true, Ordering::Relaxed)
        {
            let last: Vec<String> = parts[n]
                .iter()
                .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                .map(|s| s.chars().take(200).collect())
                .collect();
            tracing::error!(why, "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}");
            crate::host::log_removal_context();
        }
        let _ = found[n].set(looked);
    });
    for (index, shows) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
        let range = shows.map(|((shadow, from, to, resource), written)| {
            if written {
                unordered.push((shadow.clone(), from, to));
            }
            (shadow, from, to, resource)
        });
        ranges.set(index, range);
    }
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Recompute only copies whose boundary slot changed; no 83k-slot HashMap rebuild!
    ranges.resolve_dirty();
    let views = ranges.views;
    let copies = ranges.spans.len();
    let bytes: u64 = ranges
        .spans
        .values()
        .filter(|s| !s.copy.in_place())
        .map(|s| s.to - s.from)
        .sum();
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on). The pass
    // costs some 30 ms a frame this way.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("PORTSIDE_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let mut found = Vec::with_capacity(copies);
    let mut next_unwatched = std::collections::HashMap::new();
    for span in ranges.spans.values() {
        let shadow = &span.copy;
        // In-place shadows read title memory directly and never need `Step::Refresh`.
        if shadow.in_place() {
            continue;
        }
        let (from, to) = (span.from, span.to);
        if every > 1 && shadow.unwatched() {
            let id = shadow.id();
            if let Some(&(last, low, high)) = unwatched.get(&id)
                && frame >= last && frame - last < every && low <= from && to <= high
            {
                next_unwatched.insert(id, (last, low, high));
                continue;
            }
            next_unwatched.insert(id, (frame, from, to));
        }
        found.push((shadow.clone(), from, to.min(from + shadow.left(from))));
    }
    *unwatched = next_unwatched;
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies,
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

/// Whether redundant host target binds and fixed-function state setters are
/// skipped (`PORTSIDE_BIND_CACHE=0` always issues every D3D12 call).
fn bind_cache() -> bool {
    static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| std::env::var("PORTSIDE_BIND_CACHE").map_or(true, |v| v != "0"))
}

/// Whether missing view/sampler descriptor heap slots on title command lists
/// unify onto the title's primary shader-visible view/sampler heaps (falling
/// back to private 1-slot host heaps only when no primary heap exists yet) to
/// eliminate NVIDIA full-GPU WFI flushes on `SetDescriptorHeaps` switches
/// (`PORTSIDE_UNIFY_HEAPS=0` restores legacy fallback heaps for A/B testing).
fn unify_heaps_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_UNIFY_HEAPS").is_none_or(|v| v != "0"))
}

/// Resolves one host descriptor heap slot (view or sampler), preferring the
/// title's explicitly bound heap, then the title's primary shader-visible heap
/// when `unify` is enabled, and finally the private 1-slot host fallback heap.
#[inline]
fn resolve_heap_slot<T>(
    bound: Option<T>,
    unify: bool,
    primary: impl FnOnce() -> Option<T>,
    fallback: impl FnOnce() -> Option<T>,
) -> Option<T> {
    bound.or_else(|| {
        if unify {
            primary().or_else(fallback)
        } else {
            fallback()
        }
    })
}

/// D3D12 default `OMSetBlendFactor` value (`[1.0, 1.0, 1.0, 1.0]`) as raw bits.
const DEFAULT_BLEND_BITS: [u32; 4] = [1.0f32.to_bits(); 4];
/// D3D12 default `OMSetDepthBounds` value (`(0.0, 1.0)`) as raw bits.
const DEFAULT_DEPTH_BOUNDS_BITS: [u32; 2] = [0.0f32.to_bits(), 1.0f32.to_bits()];

/// Which D3D12 default OM fixed-function states must be restored before a
/// graphics draw executes on a coalesced host command list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DefaultGraphicsRestore {
    stencil: bool,
    blend: bool,
    depth_bounds: bool,
    targets: bool,
}

/// Bitwise representation of a `D3D12_VIEWPORT` for exact equality checks
/// (distinguishing `-0.0` / `+0.0` and matching identical `NaN` payloads).
#[inline]
fn viewport_bits(v: &D3D12_VIEWPORT) -> [u32; 6] {
    [
        v.TopLeftX.to_bits(),
        v.TopLeftY.to_bits(),
        v.Width.to_bits(),
        v.Height.to_bits(),
        v.MinDepth.to_bits(),
        v.MaxDepth.to_bits(),
    ]
}

impl State {
    /// Minimum dynamic descriptor slab carved per list to amortize
    /// `HostHeap::dynamic` mutex acquisitions across consecutive tables/views.
    const DYNAMIC_SLAB: u32 = 128;

    /// Allocates `n` consecutive dynamic slots from `host`, bump-allocating out
    /// of this list's per-list 128-slot slab whenever possible and falling back
    /// to an exact `n`-slot request if a full slab is unavailable.
    fn alloc_dynamic(
        &mut self,
        heap_ptr: usize,
        host: &crate::descriptor::host::HostHeap,
        n: u32,
    ) -> Option<u32> {
        if n == 0 {
            return None;
        }
        let host_id = host.id();
        if self.dynamic_slab.0 == heap_ptr
            && self.dynamic_slab.1 == host_id
            && self.dynamic_slab.3 >= n
        {
            let first = self.dynamic_slab.2;
            self.dynamic_slab.2 += n;
            self.dynamic_slab.3 -= n;
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::TablesMade, 1);
                crate::copystat::add(crate::copystat::C::TablesMadeSlots, u64::from(n));
            }
            return Some(first);
        }
        if self.dynamic_slab.3 > 0 {
            self.trim_dynamic_slab_on(Some((heap_ptr, host)));
        }
        let want = n.max(Self::DYNAMIC_SLAB);
        let take = || {
            host.dynamic(want)
                .map(|first| (first, want))
                .or_else(|| (want > n).then(|| host.dynamic(n)).flatten().map(|first| (first, n)))
        };
        // A short table's last try ([`crate::descriptor::host::last_resort`]).
        let last = || {
            (n <= crate::descriptor::host::SMALL_TABLE && crate::descriptor::host::last_resort())
                .then(|| host.dynamic_last(n))
                .flatten()
                .map(|first| (first, n))
        };
        // Out of slots: first the tables of lists that have run and wait
        // for the helper to give them back (outdoors on the deck the pool
        // ran out: 30-90 indirect draws a frame dropped), then what is in
        // the air, then the long tables' kept slots. (Waiting for lists
        // submitted meanwhile, up to 4 ms, never found room: the slots were
        // held by lists the title had not submitted yet, steer-22.)
        let at_once = take();
        let waited = at_once.is_none();
        let Some((first, got)) = at_once
            .or_else(|| {
                (crate::host::reclaim_tables() && crate::host::release_landed_tables()).then(take).flatten()
            })
            .or_else(|| {
                // The next landing at a time, no more of them than flights
                // in the air now (each lands one or more), then everything
                // as before.
                if crate::host::tables_settle_some() {
                    for _ in 0..crate::host::flights_in_air().min(64) {
                        let more = crate::host::settle_some_for_tables();
                        if crate::host::reclaim_tables() {
                            crate::host::release_landed_tables();
                        }
                        if let Some(got) = take() {
                            return Some(got);
                        }
                        if !more {
                            return None;
                        }
                    }
                }
                crate::host::settle_for_fence();
                if crate::host::reclaim_tables() {
                    crate::host::release_landed_tables();
                }
                take()
            })
            .or_else(&last)
        else {
            crate::descriptor::host::note_table_not_made(n, host.dynamic_free());
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::TablesLost, 1);
                add(C::TablesLostSlots, u64::from(n));
                add(C::TablesLostFree, u64::from(host.dynamic_free()));
                add(C::TablesLostSent, SENT_HELD.load(Ordering::Relaxed));
            }
            return None;
        };
        if waited {
            crate::descriptor::host::note_table_waited();
        }
        self.dynamic.push((heap_ptr, host_id, first, got));
        if got > n {
            self.dynamic_slab = (heap_ptr, host_id, first + n, got - n);
        }
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::TablesMade, 1);
            crate::copystat::add(crate::copystat::C::TablesMadeSlots, u64::from(n));
        }
        Some(first)
    }

    /// Returns any unused tail slots of this list's per-list dynamic slab back
    /// to its host heap and trims the matching tail entry of `self.dynamic`.
    pub(crate) fn trim_dynamic_slab(&mut self) {
        self.trim_dynamic_slab_on(None);
    }

    fn trim_dynamic_slab_on(&mut self, current: Option<(usize, &crate::descriptor::host::HostHeap)>) {
        let (heap_ptr, host_id, next_slot, remaining) =
            std::mem::replace(&mut self.dynamic_slab, (0, 0, 0, 0));
        if remaining == 0 {
            return;
        }
        let trimmed = Self::trim_dynamic_tail(&mut self.dynamic, heap_ptr, host_id, next_slot, remaining);
        if trimmed {
            if let Some((cur_ptr, host)) = current
                && cur_ptr == heap_ptr
                && host.id() == host_id
            {
                host.release(host_id, next_slot, remaining);
            } else {
                crate::descriptor::release_dynamic(heap_ptr, host_id, next_slot, remaining);
            }
        }
    }

    /// Trims `remaining` unused tail slots ending at `next_slot + remaining`
    /// from the matching entry in `dynamic`. Returns whether an entry matched.
    fn trim_dynamic_tail(
        dynamic: &mut Vec<(usize, u64, u32, u32)>,
        heap_ptr: usize,
        host_id: u64,
        next_slot: u32,
        remaining: u32,
    ) -> bool {
        let slab_end = next_slot.saturating_add(remaining);
        let matches = |entry: &(usize, u64, u32, u32)| {
            entry.0 == heap_ptr
                && entry.1 == host_id
                && entry.2.saturating_add(entry.3) == slab_end
                && entry.3 >= remaining
        };
        if let Some(last) = dynamic.last_mut()
            && matches(last)
        {
            last.3 -= remaining;
            if last.3 == 0 {
                dynamic.pop();
            }
            return true;
        }
        if let Some(pos) = dynamic.iter().rposition(matches) {
            dynamic[pos].3 -= remaining;
            if dynamic[pos].3 == 0 {
                dynamic.remove(pos);
            }
            return true;
        }
        false
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        self.trim_dynamic_slab();
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// Resets ONLY title-logical command-list state at a coalesced title-list
    /// boundary while preserving all live host D3D12 command-list bindings,
    /// caches, dynamic descriptor allocations, and indirect clamp state on the
    /// underlying [`HostList`].
    ///
    /// D3D12 default OM fixed-function state (`stencil = 0`, `blend = [1.0; 4]`,
    /// `depth_bounds = (0.0, 1.0)`, empty render targets) is restored lazily
    /// before the next graphics draw by [`State::restore_default_graphics_state`]
    /// if the new title list did not explicitly bind that state.
    #[allow(dead_code)]
    pub(crate) fn reset_title_keep_host(&mut self, initial_pipeline: usize) {
        self.pipeline = initial_pipeline;
        self.cached_pipeline = None;
        self.heaps = [0; 2];
        self.invalidate_heap_cache();
        self.direct_table_cache.clear();
        self.tested_depth_read = false;
        self.graphics.clear();
        self.compute.clear();
        self.vertex = [VertexView::default(); 32];
        self.index = IndexView::default();
        self.vb_clean_mask = 0;
        self.ib_clean = false;
        self.targets.clear();
        self.targets_square_512 = false;
        self.target_handles.clear();
        self.depth = 0;
        self.depth_handle = 0;
        self.depth_state = 0;
        self.depth_subresources = None;
        self.targets_set = false;
        self.targets_prepared = None;
        self.topology = 0;
        self.topology_set = false;
        self.viewports.clear();
        self.scissors.clear();
        self.blend = None;
        self.stencil = None;
        self.depth_bounds = None;
        #[cfg(feature = "diagnostics")]
        self.user.clear();
        self.ambient_tables.clear();
        // Advance every binding-change counter so indirect executions in the
        // new title list never falsely merge with a prior list's held run.
        self.rebinds.constants[0] = self.rebinds.constants[0].wrapping_add(1);
        self.rebinds.constants[1] = self.rebinds.constants[1].wrapping_add(1);
        self.rebinds.tables[0] = self.rebinds.tables[0].wrapping_add(1);
        self.rebinds.tables[1] = self.rebinds.tables[1].wrapping_add(1);
        self.rebinds.views[0] = self.rebinds.views[0].wrapping_add(1);
        self.rebinds.views[1] = self.rebinds.views[1].wrapping_add(1);
        self.rebinds.heaps = self.rebinds.heaps.wrapping_add(1);
        self.rebinds.ia = self.rebinds.ia.wrapping_add(1);
    }

    /// Flushes any held indirect run that reads `IASetPrimitiveTopology`
    /// (`Draw` / `DrawIndexed`); `Mesh` and `Dispatch` ignore IA topology so
    /// they stay mergeable across topology changes.
    #[inline]
    fn flush_indirect_for_ia_topology(list: &HostList) {
        let skip = list.is_holding()
            && list
                .indirect_run()
                .as_ref()
                .is_some_and(|(r, h)| h.is_some() && !matches!(r.kind, 0 | 1));
        if !skip {
            list.title_call();
        }
    }

    /// Flushes any held graphics indirect run (`Draw` / `DrawIndexed` / `Mesh`)
    /// before graphics OM/RS state setters; compute `Dispatch` ignores all
    /// graphics pipeline state so it stays mergeable across OM/RS updates.
    #[inline]
    fn flush_indirect_for_graphics_state(list: &HostList) {
        let skip = list.is_holding()
            && list
                .indirect_run()
                .as_ref()
                .is_some_and(|(r, h)| h.is_some() && r.kind == 2);
        if !skip {
            list.title_call();
        }
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        if bind_cache() && self.host_topology == Some(host) {
            return;
        }
        self.host_topology = Some(host);
        Self::flush_indirect_for_ia_topology(list);
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
        list.mark_d3d_cmd();
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        let ptr = pipeline as usize;
        if self.pipeline != ptr {
            self.pipeline = ptr;
            self.cached_pipeline = None;
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let was = std::mem::take(&mut self.heaps);
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
        if was != self.heaps {
            self.rebinds.heaps += 1;
            self.invalidate_heap_cache();
            self.direct_table_cache.clear();
        }
    }

    /// Per-category binding-change counters ([`crate::indirect::merge::Rebinds`]).
    pub(crate) fn rebinds(&self) -> crate::indirect::merge::Rebinds {
        self.rebinds
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        let changed = set(self.roots(compute), slot, Root::Table(handle));
        if changed {
            self.rebinds.tables[usize::from(compute)] += 1;
            if let Ok(s) = u8::try_from(slot) {
                self.direct_table_cache.invalidate_slot(compute, s);
            }
        }
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        let changed = set(self.roots(compute), slot, Root::View(address));
        if changed {
            self.rebinds.views[usize::from(compute)] += 1;
            if let Ok(s) = u8::try_from(slot) {
                self.direct_table_cache.invalidate_slot(compute, s);
            }
        }
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        let mut changed = false;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            changed = set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
                changed = true;
            }
            changed |= c[offset as usize..end] != *values;
            c[offset as usize..end].copy_from_slice(values);
        }
        if changed {
            self.rebinds.constants[usize::from(compute)] += 1;
            if let Ok(slot_u8) = u8::try_from(slot) {
                self.direct_table_cache.invalidate_slot(compute, slot_u8);
            }
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let mut changed = false;
        for (i, v) in views.iter().enumerate() {
            let idx = start as usize + i;
            if let Some(slot) = self.vertex.get_mut(idx)
                && *slot != *v
            {
                *slot = *v;
                changed = true;
                if idx < 32 {
                    self.vb_clean_mask &= !(1u32 << idx);
                }
            }
        }
        self.rebinds.ia += u64::from(changed);
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let mut changed = false;
        let end = (start as usize).saturating_add(count as usize).min(32);
        for idx in (start as usize)..end {
            if self.vertex[idx] != VertexView::default() {
                self.vertex[idx] = VertexView::default();
                changed = true;
                self.vb_clean_mask &= !(1u32 << idx);
            }
        }
        self.rebinds.ia += u64::from(changed);
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let index = view.copied().unwrap_or_default();
        let changed = self.index != index;
        if changed {
            self.index = index;
            self.ib_clean = false;
        }
        self.rebinds.ia += u64::from(changed);
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `PORTSIDE_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        let mut views: [(Option<&ID3D12Resource>, Option<D3D12_RENDER_TARGET_VIEW_DESC>); 8] =
            [const { (None, None) }; 8];
        let mut keys = [(0usize, (0usize, [0u32; 7])); 8];
        let mut count = 0usize;
        for &h in handles.iter().take(8) {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views[count] = (None, Some(desc));
                    keys[count] = (0, record.key());
                    count += 1;
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views[count] = (Some(texture), record.desc());
            keys[count] = (texture.as_raw() as usize, record.key());
            count += 1;
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        self.depth_subresources = None;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            let desc = record.depth_desc();
            let key = record.key();
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, desc.as_ref());
            self.depth_subresources = Some(crate::resource::dsv_twin_subresources(
                key.1[0],
                desc.as_ref(),
                None,
            ));
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, key, desc))
        });
        let now = TargetSet {
            rtvs: keys,
            count: count as u8,
            dsv: dsv.as_ref().map(|(texture, key, _)| (texture.as_raw() as usize, *key)),
        };
        if bind_cache() && self.host_targets == Some(now) {
            self.targets_square_512 = self.host_targets_square_512;
            return;
        }
        self.host_targets = Some(now);
        self.targets_prepared = None;
        self.direct_table_cache.clear();
        self.targets_square_512 = self.targets.len() >= 4
            && self
                .targets
                .first()
                .and_then(|&t| crate::resource::texture_kind(t as This))
                .is_some_and(|(w, h, _)| w >= 512 && w == u64::from(h));
        self.host_targets_square_512 = self.targets_square_512;
        Self::flush_indirect_for_graphics_state(list);
        let mut rtvs = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 8];
        for (dst, (texture, desc)) in rtvs[..count].iter_mut().zip(&views[..count]) {
            *dst = host.rtv(*texture, desc.as_ref());
        }
        let dsv = dsv.map(|(texture, _, desc)| host.dsv(texture, desc.as_ref()));
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                count as u32,
                (count > 0).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
        list.mark_d3d_cmd();
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once when changed, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        if bind_cache()
            && let Some(cached) = &self.host_viewports
            && cached.len() == viewports.len()
            && viewports.iter().zip(cached).all(|(v, b)| viewport_bits(v) == *b)
        {
            if self.viewports.len() != viewports.len() {
                self.viewports.clear();
                self.viewports.extend_from_slice(viewports);
            }
            return;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        let cached = self.host_viewports.get_or_insert_with(Vec::new);
        cached.clear();
        cached.extend(viewports.iter().map(viewport_bits));
        Self::flush_indirect_for_graphics_state(list);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            self.scissors.clear();
            self.scissors.extend_from_slice(rects);
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            if bind_cache()
                && let Some(cached) = &self.host_scissors
                && cached.len() == rects.len()
                && cached.iter().all(|r| *r == full)
            {
                return;
            }
            let cached = self.host_scissors.get_or_insert_with(Vec::new);
            cached.clear();
            cached.resize(rects.len(), full);
            Self::flush_indirect_for_graphics_state(list);
            crate::draw::scissors(list, cached);
            return;
        }
        if bind_cache()
            && let Some(cached) = &self.host_scissors
            && cached.as_slice() == rects
        {
            if self.scissors.len() != rects.len() {
                self.scissors.clear();
                self.scissors.extend_from_slice(rects);
            }
            return;
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        let cached = self.host_scissors.get_or_insert_with(Vec::new);
        cached.clear();
        cached.extend_from_slice(rects);
        Self::flush_indirect_for_graphics_state(list);
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        // D3D12 specifies NULL blend factor as `[1.0, 1.0, 1.0, 1.0]`.
        let value = factor.copied().unwrap_or([1.0; 4]);
        let bits = value.map(f32::to_bits);
        self.blend = Some(value);
        if bind_cache() && self.host_blend == Some(bits) {
            return;
        }
        self.host_blend = Some(bits);
        Self::flush_indirect_for_graphics_state(list);
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        if bind_cache() && self.host_stencil == Some(reference) {
            return;
        }
        self.host_stencil = Some(reference);
        Self::flush_indirect_for_graphics_state(list);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        let bits = [min.to_bits(), max.to_bits()];
        if bind_cache() && self.host_depth_bounds == Some(bits) {
            return;
        }
        self.host_depth_bounds = Some(bits);
        Self::flush_indirect_for_graphics_state(list);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.clamp_sync.reset();
        self.direct_table_cache.clear();
        self.tested_depth_read = false;
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.root_cache[0].invalidate();
        self.root_cache[1].invalidate();
        self.vb_clean_mask = 0;
        self.bound_vb = [None; 32];
        self.ib_clean = false;
        self.bound_ib = None;
        self.targets_prepared = None;
        self.host_heaps = [0; 2];
        self.host_bound_heaps = [0; 2];
        self.host_heaps_set = false;
        self.host_topology = None;
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        self.host_targets_square_512 = false;
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        self.host_viewports = None;
        if !self.viewports.is_empty() {
            let cached = self.host_viewports.get_or_insert_with(Vec::new);
            cached.extend(self.viewports.iter().map(viewport_bits));
            crate::draw::viewports(list, &self.viewports);
        }
        self.host_scissors = None;
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        self.host_blend = None;
        if let Some(factor) = self.blend {
            self.host_blend = Some(factor.map(f32::to_bits));
            crate::draw::blend_factor(list, Some(&factor));
        }
        self.host_stencil = None;
        if let Some(reference) = self.stencil {
            self.host_stencil = Some(reference);
            crate::draw::stencil_ref(list, reference);
        }
        self.host_depth_bounds = None;
        if let Some([min, max]) = self.depth_bounds {
            self.host_depth_bounds = Some([min.to_bits(), max.to_bits()]);
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`portside_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use portside_shader::emit::{
            USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_ROOT_SRV, USER_ROOT_UAV, USER_VIEW_ADDRESS,
            USER_VIEW_BIAS,
        };
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == portside_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        if kind == USER_ROOT_SRV || kind == USER_ROOT_UAV {
            if self.heaps[0] == 0 {
                return 0;
            }
            let is_uav = kind == USER_ROOT_UAV;
            let heap_ptr =
                std::ptr::from_ref(crate::descriptor::heap(self.heaps[0] as This)) as usize;
            let addr = match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(a)) => a,
                _ => 0,
            };
            let slots = if is_uav {
                &self.root_uav_slots
            } else {
                &self.root_srv_slots
            };
            return slots
                .get(&(heap_ptr, addr | (1u64 << 63)))
                .or_else(|| slots.get(&(heap_ptr, addr)))
                .map_or(0, |&(idx, _, _)| idx);
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
        name: &str,
        unpacks: crate::memory::Unpack,
    ) -> Option<crate::memory::Ready> {
        let (_, Some(heap)) = self.bound_heap(0)? else {
            return None;
        };
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        for u in &t.host.user_data {
            if u.root == RootType::Other(portside_shader::emit::USER_VIEW_ADDRESS) {
                addresses.push(self.view_address(compute, u.slot, u.dword));
            }
        }
        #[cfg(feature = "diagnostics")]
        if use_ != crate::memory::Use::Reads {
            log_builder_dispatch(name, std::ptr::from_ref(list) as usize, &addresses, &written, &constants, t.threads);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = name;
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads, unpacks)
    }

    /// Resolves and caches the host pipeline for `self.pipeline` on `State`,
    /// avoiding repeated `Pipeline` -> `Arc<Pending>` -> `OnceLock` chasing
    /// across consecutive draws/dispatches with the same bound PSO.
    #[inline]
    fn resolve_pipeline(&mut self) -> Option<&'static HostPipeline> {
        let key = self.pipeline;
        if let Some((k, p)) = self.cached_pipeline
            && k == key
        {
            return Some(p);
        }
        let p = crate::pipeline::host_pipeline(key as This)?;
        self.cached_pipeline = Some((key, p));
        Some(p)
    }

    /// Resolves `self.pipeline` while checking the ray-tracing structure
    /// builder gate: returns `Err(())` for disabled builder stages without
    /// queuing a pipeline build on cache miss, `Ok(None)` if not ready, and
    /// `Ok(Some(p))` when runnable.
    #[inline]
    fn resolve_pipeline_checked(&mut self) -> Result<Option<&'static HostPipeline>, ()> {
        let key = self.pipeline;
        if let Some((k, p)) = self.cached_pipeline
            && k == key
        {
            if p.is_builder() && !crate::pipeline::builder_runs() {
                return Err(());
            }
            return Ok(Some(p));
        }
        if crate::pipeline::is_builder(key as This) && !crate::pipeline::builder_runs() {
            return Err(());
        }
        Ok(self.resolve_pipeline())
    }

    /// Non-mutating pipeline lookup for diagnostics paths, reusing the cached
    /// pipeline when valid.
    #[cfg(feature = "diagnostics")]
    #[inline]
    fn peek_pipeline(&self) -> Option<&'static HostPipeline> {
        if let Some((k, p)) = self.cached_pipeline
            && k == self.pipeline
        {
            return Some(p);
        }
        crate::pipeline::host_pipeline(self.pipeline as This)
    }

    /// Invalidates cached host-heap pointers and handle range/inline caches.
    #[inline]
    fn invalidate_heap_cache(&self) {
        self.cached_host_heaps[0].set(None);
        self.cached_host_heaps[1].set(None);
        self.heap_hi[0].set(0);
        self.heap_hi[1].set(0);
        self.heap_of_cache.set(None);
    }

    /// Returns `(&'static Heap, Option<&'static HostHeap>)` for bound heap slot
    /// `idx` (`0` = view heap, `1` = sampler heap), caching `HostHeap` once made.
    #[inline]
    fn bound_heap(
        &self,
        idx: usize,
    ) -> Option<(
        &'static crate::descriptor::Heap,
        Option<&'static crate::descriptor::host::HostHeap>,
    )> {
        let h = self.heaps[idx];
        if h == 0 {
            return None;
        }
        let heap = crate::descriptor::heap(h as This);
        let host = match self.cached_host_heaps[idx].get() {
            Some(host) => Some(host),
            None => {
                let host = heap.host();
                if let Some(host) = host {
                    self.cached_host_heaps[idx].set(Some(host));
                }
                host
            }
        };
        Some((heap, host))
    }

    /// The bound heap holding `handle` and its slot index (`0` view, `1` sampler),
    /// accelerated by a 1-entry exact inline cache and verified `[start..=hi]` bounds.
    #[inline]
    fn heap_of_with_idx(&self, handle: u64) -> Option<(usize, &'static crate::descriptor::Heap)> {
        if let Some((cached_handle, idx)) = self.heap_of_cache.get()
            && cached_handle == handle
        {
            let i = usize::from(idx);
            let h = self.heaps[i];
            if h != 0 {
                return Some((i, crate::descriptor::heap(h as This)));
            }
        }
        for (i, &h) in self.heaps.iter().enumerate() {
            if h == 0 {
                continue;
            }
            let heap = crate::descriptor::heap(h as This);
            let hi = self.heap_hi[i].get();
            if hi != 0 && handle >= heap.start && handle <= hi {
                self.heap_of_cache.set(Some((handle, i as u8)));
                return Some((i, heap));
            }
            if heap.index(handle).is_some() {
                if handle > hi {
                    self.heap_hi[i].set(handle);
                }
                self.heap_of_cache.set(Some((handle, i as u8)));
                return Some((i, heap));
            }
        }
        None
    }

    /// The bound heap holding `handle`.
    #[inline]
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heap_of_with_idx(handle).map(|(_, heap)| heap)
    }

    /// The bound heap and cached host heap holding `handle`.
    #[inline]
    fn heap_and_host_of(
        &self,
        handle: u64,
    ) -> Option<(
        &'static crate::descriptor::Heap,
        &'static crate::descriptor::host::HostHeap,
    )> {
        let (idx, heap) = self.heap_of_with_idx(handle)?;
        let host = match self.cached_host_heaps[idx].get() {
            Some(host) => host,
            None => {
                let host = heap.host()?;
                self.cached_host_heaps[idx].set(Some(host));
                host
            }
        };
        Some((heap, host))
    }

    /// Brings the host list up to date for a draw using an already-resolved
    /// pipeline; false if the draw cannot run on the host.
    fn prepare_for_pipeline(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        indexed: bool,
        mesh: bool,
    ) -> bool {
        self.prepare_for_pipeline_payload(list, p, indexed, mesh, None)
    }

    /// Computes which D3D12 default OM fixed-function states need restoration
    /// before a graphics draw executes (non-zero only when a prior coalesced
    /// title list left non-default host state and the current title list did
    /// not explicitly bind that state).
    #[inline]
    fn default_graphics_restore_needed(&self) -> DefaultGraphicsRestore {
        DefaultGraphicsRestore {
            stencil: self.stencil.is_none() && self.host_stencil.is_some_and(|s| s != 0),
            blend: self.blend.is_none()
                && self.host_blend.is_some_and(|b| b != DEFAULT_BLEND_BITS),
            depth_bounds: self.depth_bounds.is_none()
                && self
                    .host_depth_bounds
                    .is_some_and(|b| b != DEFAULT_DEPTH_BOUNDS_BITS),
            targets: !self.targets_set
                && self.host_targets.as_ref().is_some_and(|t| !t.is_empty()),
        }
    }

    /// Restores any stale non-default host OM fixed-function state left over
    /// from an earlier coalesced title list before a graphics draw runs.
    #[inline]
    fn restore_default_graphics_state(&mut self, list: &HostList) {
        let need = self.default_graphics_restore_needed();
        if need.stencil {
            self.host_stencil = Some(0);
            crate::draw::stencil_ref(list, 0);
        }
        if need.blend {
            self.host_blend = Some(DEFAULT_BLEND_BITS);
            crate::draw::blend_factor(list, None);
        }
        if need.depth_bounds {
            self.host_depth_bounds = Some(DEFAULT_DEPTH_BOUNDS_BITS);
            crate::draw::depth_bounds(list, 0.0, 1.0);
        }
        if need.targets {
            self.host_targets = Some(TargetSet::EMPTY);
            self.host_targets_square_512 = false;
            self.direct_table_cache.clear();
            // SAFETY: an open list; binding 0 RTVs and no DSV restores D3D12 default OM targets.
            unsafe { list.list.OMSetRenderTargets(0, None, false, None) };
            list.mark_d3d_cmd();
        }
    }

    /// As [`State::prepare_for_pipeline`], optionally capturing the multi-arg
    /// indirect root payload in-line during the bind pass.
    fn prepare_for_pipeline_payload(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        indexed: bool,
        mesh: bool,
        out_payload: Option<&mut Option<crate::indirect::merge::MultiPayload>>,
    ) -> bool {
        note_failed("");
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            note_failed("its shader is skipped (PORTSIDE_SKIP_PIPELINES)");
            return false;
        }
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            note_failed("a pipeline of another kind");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind_inner(list, p, false, out_payload) {
            return false;
        }
        self.restore_default_graphics_state(list);
        let l = &list.list;
        let list_ptr = std::ptr::from_ref(list) as usize;
        // Vertex buffers the input layout reads (cached by `(list, epoch, slot)`).
        if p.slots != 0 {
            let epoch = list.epoch();
            let cache_on = bind_cache();
            if !cache_on || self.vb_bound_list != list_ptr || self.vb_bound_epoch != epoch {
                self.vb_clean_mask = 0;
            }
            let need = if cache_on {
                p.slots & !self.vb_clean_mask
            } else {
                p.slots
            };
            if need != 0 {
                let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
                let mut changed_mask = 0u32;
                let mut m = need;
                while m != 0 {
                    let slot = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let v = self.vertex[slot];
                    let mut view = D3D12_VERTEX_BUFFER_VIEW::default();
                    if v.address != 0
                        && v.size != 0
                        && let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size))
                    {
                        shadow.refresh(list, v.address, u64::from(v.size));
                        view = D3D12_VERTEX_BUFFER_VIEW {
                            BufferLocation: shadow.gpu(v.address),
                            SizeInBytes: v
                                .size
                                .min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                            StrideInBytes: v.stride,
                        };
                    }
                    views[slot] = view;
                    if !cache_on || self.bound_vb[slot] != Some(view) {
                        changed_mask |= 1u32 << slot;
                        self.bound_vb[slot] = Some(view);
                    }
                }
                if !cache_on {
                    let count = 32 - p.slots.leading_zeros() as usize;
                    // SAFETY: an open list; the views name live host buffers.
                    unsafe { l.IASetVertexBuffers(0, Some(&views[..count])) };
                    list.mark_d3d_cmd();
                } else {
                    if changed_mask != 0 {
                        list.mark_d3d_cmd();
                    }
                    let mut cm = changed_mask;
                    while cm != 0 {
                        let start = cm.trailing_zeros() as usize;
                        let mut end = start + 1;
                        while end < 32 && (cm & (1u32 << end)) != 0 {
                            end += 1;
                        }
                        // SAFETY: an open list; views in `start..end` name live host buffers.
                        unsafe { l.IASetVertexBuffers(start as u32, Some(&views[start..end])) };
                        let run_bits = if end - start >= 32 {
                            u32::MAX
                        } else {
                            ((1u32 << (end - start)) - 1) << start
                        };
                        cm &= !run_bits;
                    }
                }
                self.vb_clean_mask |= need;
                self.vb_bound_epoch = list.epoch();
                self.vb_bound_list = list_ptr;
            }
        }
        if indexed {
            let epoch = list.epoch();
            let cache_on = bind_cache();
            if !cache_on
                || !self.ib_clean
                || self.ib_bound_list != list_ptr
                || self.ib_bound_epoch != epoch
                || self.bound_ib.is_none()
            {
                let v = self.index;
                let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                    self.bound_ib = None;
                    self.ib_clean = false;
                    note_failed("its index buffer is not in a title buffer");
                    return false;
                };
                shadow.refresh(list, v.address, u64::from(v.size));
                let view = D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v
                        .size
                        .min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                    Format: DXGI_FORMAT(v.format as i32),
                };
                if !cache_on || self.bound_ib != Some(view) {
                    // SAFETY: an open list; the view names a live host buffer.
                    unsafe { l.IASetIndexBuffer(Some(&view)) };
                    list.mark_d3d_cmd();
                    self.bound_ib = Some(view);
                }
                self.ib_clean = true;
                self.ib_bound_epoch = list.epoch();
                self.ib_bound_list = list_ptr;
            }
        }
        // Compute wanted depth state; skip target/depth transition + twin + note_written
        // loop when `(list, epoch, depth_wanted)` has not changed since the prior draw.
        let depth_write = self.depth_state != DEPTH_READ;
        let depth_wanted = if self.depth == 0 {
            0
        } else if !depth_write {
            if self.tested_depth_read {
                DEPTH_READ | SHADER_RESOURCE
            } else {
                DEPTH_READ
            }
        } else {
            DEPTH_WRITE
        };
        if !bind_cache() || self.targets_prepared != Some((list_ptr, list.epoch(), depth_wanted)) {
            const RENDER_TARGET: u32 = 0x4;
            for &t in &self.targets {
                crate::list::ensure_state(list, t as This, RENDER_TARGET);
                crate::resource::note_written(t as This);
            }
            if self.depth != 0 {
                // A depth texture shaders also write: what they wrote, first.
                // Only mark the depth side as written when the bound DSV can write
                // depth or stencil; read-only depth testing leaves the twin in sync.
                let sub = self
                    .depth_subresources
                    .unwrap_or(crate::resource::TwinSubresources::All);
                let _ = list.twin_use_sub(self.depth as This, false, depth_write, sub);
                crate::list::ensure_state(list, self.depth as This, depth_wanted);
                if depth_write {
                    crate::resource::note_written(self.depth as This);
                }
            }
            self.targets_prepared = Some((list_ptr, list.epoch(), depth_wanted));
        }
        true
    }

    /// Commits resolved host COM descriptor heap raw pointers
    /// `[view_raw, sampler_raw]` into `State`, returning `true` when
    /// `SetDescriptorHeaps` must be emitted (and invalidating root signatures
    /// and root-argument caches). Returns `false` when the host list already
    /// has the identical resolved pair bound (zero-WFI fast path).
    #[inline]
    fn commit_resolved_heaps(&mut self, resolved: [usize; 2]) -> bool {
        self.host_heaps = self.heaps;
        if self.host_heaps_set && self.host_bound_heaps == resolved {
            return false;
        }
        self.host_bound_heaps = resolved;
        self.host_heaps_set = true;
        self.host_roots = [0; 2];
        self.root_cache[0].invalidate();
        self.root_cache[1].invalidate();
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        self.bind_inner(list, p, compute, None)
    }

    /// Core bind implementation shared by direct draws/dispatches and Call 0 of
    /// indirect runs; when `out_payload` is `Some`, captures the tightly packed
    /// multi-argument root payload in-line (zero duplicate table/CBV resolution).
    fn bind_inner(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        compute: bool,
        mut out_payload: Option<&mut Option<crate::indirect::merge::MultiPayload>>,
    ) -> bool {
        note_failed("");
        let l = &list.list;
        let side = usize::from(compute);
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.needs_view_heap()
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
            self.invalidate_heap_cache();
            self.direct_table_cache.clear();
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        // Unify missing slots onto the title's primary shader-visible view and
        // sampler heaps (matching `CardBatch` and `[view, sampler]` draws) so
        // switching `[view, 0]` <-> `[view, sampler]` never triggers an NVIDIA
        // full-GPU WFI flush or root-cache invalidation.
        if !self.host_heaps_set || self.host_heaps != self.heaps {
            let mut bound_view: Option<ID3D12DescriptorHeap> = None;
            let mut bound_sampler: Option<ID3D12DescriptorHeap> = None;
            for idx in 0..2 {
                if let Some((title_heap, Some(host_heap))) = self.bound_heap(idx) {
                    if title_heap.samplers() {
                        bound_sampler = Some(host_heap.heap.clone());
                    } else {
                        bound_view = Some(host_heap.heap.clone());
                    }
                }
            }
            let unify = unify_heaps_enabled();
            let view_heap = resolve_heap_slot(
                bound_view,
                unify,
                crate::descriptor::host::primary_view_heap,
                || crate::host::host().and_then(|h| h.fallback_view_heap().cloned()),
            );
            let sampler_heap = resolve_heap_slot(
                bound_sampler,
                unify,
                crate::descriptor::host::primary_sampler_heap,
                || crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned()),
            );
            let resolved = [
                view_heap.as_ref().map_or(0, |h| h.as_raw() as usize),
                sampler_heap.as_ref().map_or(0, |h| h.as_raw() as usize),
            ];
            let prev_bound = self.host_bound_heaps;
            let prev_set = self.host_heaps_set;
            if self.commit_resolved_heaps(resolved) {
                let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
                let mut count = 0usize;
                if let Some(h) = view_heap {
                    if !prev_set || prev_bound[0] != resolved[0] {
                        list.keep(&h);
                    }
                    heaps[count] = Some(h);
                    count += 1;
                }
                if let Some(h) = sampler_heap {
                    if !prev_set || prev_bound[1] != resolved[1] {
                        list.keep(&h);
                    }
                    heaps[count] = Some(h);
                    count += 1;
                }
                if count > 0 {
                    // SAFETY: an open list and shader-visible heaps.
                    unsafe { l.SetDescriptorHeaps(&heaps[..count]) };
                    list.mark_d3d_cmd();
                    list.set_bound_heaps(resolved);
                }
            }
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested_depth = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        let mut depth_read = false;
        self.tested_depth_read = false;
        let root = p.root_raw();
        if self.host_roots[side] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            list.mark_d3d_cmd();
            self.host_roots[side] = root;
            self.root_cache[side].invalidate();
        }
        self.root_cache[side].valid = true;
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        let pso_raw = p.pso_raw();
        if self.host_pipeline != pso_raw {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            list.mark_d3d_cmd();
            self.host_pipeline = pso_raw;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
        }
        let capture = out_payload.is_some() && p.multi_plan.is_some();
        let mut payload = crate::indirect::merge::MultiPayload::default();
        let mut payload_ok = capture;
        let bounded = crate::pipeline::host::bounded_root_srvs();
        let writes_uav = p.writes_uav();
        let quarantined = p.is_quarantined();
        let is_builder = p.is_builder();
        let is_ambient = p.ambient_role().is_some();
        for (stage_idx, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            note_unknown_writes_for_stage(list, stage, t, writes_uav, quarantined);
            let made = if t.tables.groups.is_empty() {
                self.cbv_apart.clear();
                Few::default()
            } else {
                self.tables(list, &t.tables, compute, t.stores, tested_depth, &mut depth_read)
            };
            if !made.is_empty() && made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                self.root_cache[side].invalidate();
                note_failed("a descriptor table found no free slots");
                return false;
            }
            if is_ambient {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip()) && !quarantined;
            // Title memory by address: what the shader finds it by.
            let memory = if stage.uses_memory {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if is_builder || writes && t.stores_by_address {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_, &p.name, p.unpacker) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    self.root_cache[side].invalidate();
                    note_failed("it reads title memory by address without a view heap");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            let mut resolved_heap_views = ResolvedHeapViews::default();
            for &(slot, is_uav, biased) in &stage.heap_root_views {
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(addr)) => Some(addr),
                    _ => {
                        if is_uav {
                            once!(slot, "a shader writes through a root view the title did not set");
                        } else {
                            once!(slot, "a shader reads a root view the title did not set");
                        }
                        None
                    }
                };
                let Some((index, bias)) =
                    self.resolve_heap_root_view(list, address, is_uav, biased, writes)
                else {
                    self.root_cache[side].invalidate();
                    note_failed("a root view in the heap not resolved");
                    return false;
                };
                resolved_heap_views.push(slot, is_uav, index, bias);
            }
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] = match kind {
                            portside_shader::emit::USER_ROOT_SRV => {
                                resolved_heap_views.index(u.slot, false).unwrap_or(0)
                            }
                            portside_shader::emit::USER_ROOT_UAV => {
                                resolved_heap_views.index(u.slot, true).unwrap_or(0)
                            }
                            portside_shader::emit::USER_TABLE_CBV => {
                                self.table_cbv_word(compute, &made, u.slot, u.dword)
                            }
                            portside_shader::emit::USER_VIEW_BIAS => resolved_heap_views
                                .bias(u.slot)
                                .unwrap_or_else(|| {
                                    self.host_word(compute, kind, u.slot, u.dword, memory.as_ref())
                                }),
                            _ => self.host_word(compute, kind, u.slot, u.dword, memory.as_ref()),
                        };
                        continue;
                    }
                    let fresh = if !made.is_empty() && u.root == RootType::Table {
                        made.iter().find(|m| m.0 == u.slot)
                    } else {
                        None
                    };
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                if payload_ok && dwords > 0 {
                    payload_ok &= payload.push_slice(values);
                }
                if self.root_cache[side].needs_constants(stage_idx, param, values) {
                    // SAFETY: an open list; `values` covers the parameter.
                    unsafe {
                        if compute {
                            l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        } else {
                            l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        }
                    }
                    list.mark_d3d_cmd();
                }
            }
            for &(slot, param) in &stage.root_cbvs {
                let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                else {
                    once!(slot, "a shader reads a root view the title did not set");
                    payload_ok = false;
                    continue;
                };
                let Some(gpu) = root_view_biased(list, address, false, false) else {
                    payload_ok = false;
                    continue;
                };
                if payload_ok {
                    if gpu != 0 && gpu.is_multiple_of(256) {
                        payload_ok &= payload.push_u64(gpu);
                    } else {
                        payload_ok = false;
                    }
                }
                if self.root_cache[side].needs_u64(param, gpu) {
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        if compute {
                            l.SetComputeRootConstantBufferView(param, gpu);
                        } else {
                            l.SetGraphicsRootConstantBufferView(param, gpu);
                        }
                    }
                    list.mark_d3d_cmd();
                }
            }
            let mut swept_heap = false;
            for (srv_idx, &(slot, param)) in stage.root_srvs.iter().enumerate() {
                if slot == portside_shader::emit::SLOT_MEMORY {
                    // Ours: the directory of title memory by address.
                    if let Some(m) = &memory
                        && self.root_cache[side].needs_u64(param, m.directory)
                    {
                        // SAFETY: an open list; the directory lives as
                        // long as the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootShaderResourceView(param, m.directory);
                            } else {
                                l.SetGraphicsRootShaderResourceView(param, m.directory);
                            }
                        }
                        list.mark_d3d_cmd();
                    }
                    continue;
                }
                if slot == portside_shader::emit::SLOT_STRIDES {
                    // Ours, not the title's: the shader picks buffers
                    // from the view heap by an index it computes.
                    swept_heap = true;
                    match self.heap_buffers(list) {
                        Some(gpu) => {
                            if self.root_cache[side].needs_u64(param, gpu) {
                                // SAFETY: an open list; the table lives as long
                                // as the heap the list holds.
                                unsafe {
                                    if compute {
                                        l.SetComputeRootShaderResourceView(param, gpu);
                                    } else {
                                        l.SetGraphicsRootShaderResourceView(param, gpu);
                                    }
                                }
                                list.mark_d3d_cmd();
                            }
                        }
                        None => once!("a shader picks buffers from a view heap that is not set"),
                    }
                    continue;
                }
                if slot == portside_shader::emit::SLOT_TABLE_STRIDES {
                    // Ours: the shader inspects typed view kinds for its
                    // descriptor tables only (already mirrored by `tables`),
                    // so bind the strides buffer without sweeping the heap.
                    match self.heap_strides(list) {
                        Some(gpu) => {
                            if self.root_cache[side].needs_u64(param, gpu) {
                                // SAFETY: an open list; the table lives as long
                                // as the heap the list holds.
                                unsafe {
                                    if compute {
                                        l.SetComputeRootShaderResourceView(param, gpu);
                                    } else {
                                        l.SetGraphicsRootShaderResourceView(param, gpu);
                                    }
                                }
                                list.mark_d3d_cmd();
                            }
                        }
                        None => once!("a shader inspects table view kinds without a view heap set"),
                    }
                    continue;
                }
                let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                else {
                    once!(slot, "a shader reads a root view the title did not set");
                    if bounded {
                        if !self.root_srv_table(list, None, param, compute, false) {
                            self.root_cache[side].invalidate();
                            note_failed("an unset root view's table not made");
                            return false;
                        }
                    } else {
                        payload_ok = false;
                    }
                    continue;
                };
                // The shader adds the bytes a raw view begins early by.
                let biased = stage.root_srvs_biased.get(srv_idx).copied().unwrap_or(false);
                if bounded {
                    if !self.root_srv_table(list, Some(address), param, compute, biased) {
                        self.root_cache[side].invalidate();
                        note_failed("a root view's table not made");
                        return false;
                    }
                    continue;
                }
                let Some(gpu) = root_view_biased(list, address, true, biased) else {
                    payload_ok = false;
                    continue;
                };
                if payload_ok {
                    if gpu != 0 && gpu.is_multiple_of(4) {
                        payload_ok &= payload.push_u64(gpu);
                    } else {
                        payload_ok = false;
                    }
                }
                if self.root_cache[side].needs_u64(param, gpu) {
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        if compute {
                            l.SetComputeRootShaderResourceView(param, gpu);
                        } else {
                            l.SetGraphicsRootShaderResourceView(param, gpu);
                        }
                    }
                    list.mark_d3d_cmd();
                }
            }
            // CBV Raw Twins: shaders that access `ResourceDescriptorHeap` via
            // `s_buffer_load` alone omit `SLOT_STRIDES` from `stage.root_srvs`
            // yet still require the bindless heap buffer/texture sweep.
            if bindless_sweep_needed(swept_heap, t.host.uses_resource_heap) {
                let _ = self.heap_buffers(list);
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == portside_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory
                        && self.root_cache[side].needs_u64(param, m.faults)
                    {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                        list.mark_d3d_cmd();
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                let Some(direct_gpu) = self.root_uav(list, address, param, compute, writes) else {
                    self.root_cache[side].invalidate();
                    note_failed("a root UAV not made");
                    return false;
                };
                if payload_ok && !bounded {
                    match direct_gpu {
                        Some(gpu) if gpu != 0 && gpu.is_multiple_of(16) => {
                            payload_ok &= payload.push_u64(gpu);
                        }
                        _ => payload_ok = false,
                    }
                }
            }
        }
        self.tested_depth_read = depth_read;
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        if let Some(out) = out_payload.as_deref_mut() {
            if payload_ok
                && let Some(plan) = p.multi_plan.as_ref()
                && payload.len() == plan.payload_dwords
            {
                *out = Some(payload);
            } else {
                *out = None;
            }
        }
        true
    }

    /// Prepares the per-record multi-argument root payload for a candidate
    /// `Verdict::JoinsMulti` call (`k >= 1`) WITHOUT holding `list.indirect_run()`.
    ///
    /// Runs `tables()` and resolves CBVs (plus direct root SRVs/UAVs under
    /// `PORTSIDE_ROOT_SRV_DIRECT=1`). Any in-list GPU barrier/copy triggered by
    /// `tables()` flushes Calls `0..k-1` first via `list.note_gpu_barrier()`,
    /// clearing `list.is_holding()` so the caller falls through cleanly.
    ///
    /// Returns:
    /// - `Err(())`: dynamic descriptor table OOM (drop draw)
    /// - `Ok(None)`: unset/unaligned CBV/view or barrier fired (fall back to Step D)
    /// - `Ok(Some(payload))`: valid `plan.payload_dwords` payload ready for `place_multi`
    fn prepare_multi_payload(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        plan: &crate::pipeline::host::MultiPlan,
        compute: bool,
    ) -> Result<Option<crate::indirect::merge::MultiPayload>, ()> {
        let tested_depth = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        let mut depth_read = false;
        let bounded = crate::pipeline::host::bounded_root_srvs();
        let writes_uav = p.writes_uav();
        let quarantined = p.is_quarantined();
        let mut payload = crate::indirect::merge::MultiPayload::default();

        for stage in &p.stages {
            let t = stage.translated();
            note_unknown_writes_for_stage(list, stage, t, writes_uav, quarantined);
            let made = if t.tables.groups.is_empty() {
                self.cbv_apart.clear();
                Few::default()
            } else {
                self.tables(list, &t.tables, compute, t.stores, tested_depth, &mut depth_read)
            };
            if !made.is_empty() && made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return Err(());
            }
            // If `tables()` recorded an in-list barrier/copy, `0..k-1` already flushed.
            if !list.is_holding() {
                return Ok(None);
            }
            let writes = (t.stores || !write_skip()) && !quarantined;
            let mut resolved_heap_views = ResolvedHeapViews::default();
            for &(slot, is_uav, biased) in &stage.heap_root_views {
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(addr)) => Some(addr),
                    _ => None,
                };
                let Some((index, bias)) =
                    self.resolve_heap_root_view(list, address, is_uav, biased, writes)
                else {
                    return Err(());
                };
                resolved_heap_views.push(slot, is_uav, index, bias);
            }
            if let Some((_, dwords)) = stage.user_data
                && dwords > 0
            {
                let mut room = [0u32; 64];
                let Some(values) = room.get_mut(..dwords as usize) else {
                    return Ok(None);
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] = match kind {
                            portside_shader::emit::USER_ROOT_SRV => {
                                resolved_heap_views.index(u.slot, false).unwrap_or(0)
                            }
                            portside_shader::emit::USER_ROOT_UAV => {
                                resolved_heap_views.index(u.slot, true).unwrap_or(0)
                            }
                            portside_shader::emit::USER_TABLE_CBV => {
                                self.table_cbv_word(compute, &made, u.slot, u.dword)
                            }
                            portside_shader::emit::USER_VIEW_BIAS => resolved_heap_views
                                .bias(u.slot)
                                .unwrap_or_else(|| {
                                    self.host_word(compute, kind, u.slot, u.dword, None)
                                }),
                            _ => self.host_word(compute, kind, u.slot, u.dword, None),
                        };
                        continue;
                    }
                    let fresh = if !made.is_empty() && u.root == RootType::Table {
                        made.iter().find(|m| m.0 == u.slot)
                    } else {
                        None
                    };
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                if !payload.push_slice(values) {
                    return Ok(None);
                }
            }
            for &(slot, _) in &stage.root_cbvs {
                let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                else {
                    return Ok(None);
                };
                let Some(gpu) = root_view_biased(list, address, false, false) else {
                    return Ok(None);
                };
                if gpu == 0 || !gpu.is_multiple_of(256) || !payload.push_u64(gpu) {
                    return Ok(None);
                }
            }
            if !bounded {
                for (srv_idx, &(slot, _)) in stage.root_srvs.iter().enumerate() {
                    if slot == portside_shader::emit::SLOT_STRIDES
                        || slot == portside_shader::emit::SLOT_TABLE_STRIDES
                        || slot == portside_shader::emit::SLOT_MEMORY
                    {
                        continue;
                    }
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        return Ok(None);
                    };
                    let biased = stage.root_srvs_biased.get(srv_idx).copied().unwrap_or(false);
                    let Some(gpu) = root_view_biased(list, address, true, biased) else {
                        return Ok(None);
                    };
                    if gpu == 0 || !gpu.is_multiple_of(4) || !payload.push_u64(gpu) {
                        return Ok(None);
                    }
                }
                for &(slot, _) in &stage.root_uavs {
                    if slot == portside_shader::emit::SLOT_FAULTS {
                        continue;
                    }
                    let address = match self.roots_ref(compute).get(usize::from(slot)) {
                        Some(&Root::View(address)) => Some(address),
                        _ => None,
                    };
                    let Some(gpu) = self.direct_root_uav_gpu(list, address, writes) else {
                        return Ok(None);
                    };
                    if gpu == 0 || !gpu.is_multiple_of(16) || !payload.push_u64(gpu) {
                        return Ok(None);
                    }
                }
            }
        }
        if !list.is_holding() || payload.len() != plan.payload_dwords {
            return Ok(None);
        }
        list.twins_written();
        Ok(Some(payload))
    }

    /// Resolves a direct (16-byte-aligned) GPU virtual address for a title root
    /// UAV under `PORTSIDE_ROOT_SRV_DIRECT=1`, refreshing and marking GPU writes.
    fn direct_root_uav_gpu(
        &self,
        list: &HostList,
        address: Option<u64>,
        writes: bool,
    ) -> Option<u64> {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("PORTSIDE_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let a = address?;
        let s = crate::shadow::find(a, 1)?;
        // SAFETY: a live buffer.
        let flags = unsafe { s.buffer.GetDesc() }.Flags;
        if flags.0 & UNORDERED == 0 {
            once!("a root UAV of a buffer whose host copy shaders cannot write");
            return None;
        }
        let len = s.left(a).min(limit);
        s.refresh(list, a, len);
        if writes {
            #[cfg(feature = "diagnostics")]
            crate::host::wide_write(a, len, self.pipeline);
            s.gpu_writes(list, a, len);
        }
        // From the 16 bytes below: the shader adds the rest.
        // SAFETY: a live buffer.
        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
        Some(base + ((s.gpu(a) - base) & !15))
    }

    /// Resolves a bounded raw SRV (`is_uav == false`) or UAV (`is_uav == true`)
    /// view in the bound view heap, refreshing `Shadow` (and marking `gpu_writes`
    /// when `is_uav && writes`). Uses L1 per-list cache -> L2 `HostHeap::root_view_cache`
    /// -> safe per-list `alloc_dynamic(1)` fallback. Returns `(heap_slot_index, bias_0_15)`,
    /// or `None` only if no view heap is bound or dynamic slot allocation fails.
    fn resolve_heap_root_view(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        is_uav: bool,
        biased: bool,
        writes: bool,
    ) -> Option<(u32, u32)> {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static UAV_LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = if is_uav {
            *UAV_LIMIT.get_or_init(|| {
                std::env::var("PORTSIDE_ROOT_UAV_MB")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .map_or(u64::MAX, |mb| mb << 20)
            })
        } else {
            u64::MAX
        };
        let Some((heap, Some(host))) = self.bound_heap(0) else {
            if is_uav {
                once!("a root UAV without a bound view heap: the draw is dropped");
            } else {
                once!("a root SRV without a bound view heap: the draw is dropped");
            }
            return None;
        };
        let heap_ptr = std::ptr::from_ref(heap) as usize;
        let key = (heap_ptr, address.unwrap_or(0) | u64::from(biased) << 63);
        #[cfg(feature = "diagnostics")]
        let pipeline = self.pipeline;
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = if is_uav { s.left(a).min(limit) } else { s.left(a) };
            s.refresh(list, a, len);
            if is_uav && writes {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, len, pipeline);
                s.gpu_writes(list, a, len);
            }
        };
        // L1: per-list fast hit (avoids global `shadow::find` RwLock).
        {
            let slots = if is_uav {
                &self.root_uav_slots
            } else {
                &self.root_srv_slots
            };
            if let Some(&(index, bias, ref shadow)) = slots.get(&key) {
                if let (Some(a), Some(s)) = (address, shadow.as_ref()) {
                    ready(a, s);
                }
                return Some((index, bias));
            }
        }
        // L1 miss: resolve shadow and compute aligned view range.
        let shadow = address.and_then(|a| {
            let s = crate::shadow::find(a, 1)?;
            if is_uav {
                // SAFETY: a live buffer.
                let flags = unsafe { s.buffer.GetDesc() }.Flags;
                if flags.0 & UNORDERED == 0 {
                    once!("a root UAV of a buffer whose host copy shaders cannot write");
                    return None;
                }
            }
            Some((a, s))
        });
        let alloc_null = |state: &mut Self| -> Option<u32> {
            if let Some(slot) = host.null_raw_slot(is_uav) {
                return Some(slot);
            }
            let slot = state.alloc_dynamic(heap_ptr, host, 1)?;
            if is_uav {
                host.null_raw_uav_at(slot);
            } else {
                host.null_raw_at(slot);
            }
            Some(slot)
        };
        let (index, bias) = match &shadow {
            Some((a, s)) => {
                // `Shadow::offset(a)` == `s.gpu(a) - s.buffer.GetGPUVirtualAddress()`
                // (avoids a COM virtual call on every miss).
                let offset = s.offset(*a);
                let raw_len = if is_uav {
                    s.left(*a).min(limit)
                } else {
                    s.left(*a)
                };
                if is_uav || biased {
                    let bias = offset & 15;
                    let aligned_off = offset - bias;
                    let view_len = raw_len.saturating_add(bias);
                    let cache_key = crate::descriptor::host::RootViewKey {
                        shadow_id: s.id(),
                        offset: aligned_off,
                        len: view_len,
                        is_uav,
                    };
                    let slot = match host.cached_root_view(cache_key, &s.buffer) {
                        Some(slot) => slot,
                        None => {
                            let slot = self.alloc_dynamic(heap_ptr, host, 1)?;
                            if is_uav {
                                host.raw_uav_at(slot, &s.buffer, aligned_off, view_len);
                            } else {
                                host.raw_at(slot, &s.buffer, aligned_off, view_len);
                            }
                            slot
                        }
                    };
                    ready(*a, s);
                    (slot, bias as u32)
                } else if offset.is_multiple_of(16) {
                    let cache_key = crate::descriptor::host::RootViewKey {
                        shadow_id: s.id(),
                        offset,
                        len: raw_len,
                        is_uav: false,
                    };
                    let slot = match host.cached_root_view(cache_key, &s.buffer) {
                        Some(slot) => slot,
                        None => {
                            let slot = self.alloc_dynamic(heap_ptr, host, 1)?;
                            host.raw_at(slot, &s.buffer, offset, raw_len);
                            slot
                        }
                    };
                    ready(*a, s);
                    (slot, 0)
                } else {
                    once!(
                        address = format_args!("{a:#x}"),
                        "a root SRV not on 16 bytes reads zeros"
                    );
                    let slot = alloc_null(self)?;
                    ready(*a, s);
                    (slot, 0)
                }
            }
            None => (alloc_null(self)?, 0),
        };
        let slots = if is_uav {
            &mut self.root_uav_slots
        } else {
            &mut self.root_srv_slots
        };
        slots.insert(key, (index, bias, shadow.map(|(_, s)| s)));
        Some((index, bias))
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `PORTSIDE_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). Returns `None` if the draw must be dropped;
    /// `Some(Some(gpu))` for a direct root UAV, `Some(None)` for a tabled view.
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> Option<Option<u64>> {
        let side = usize::from(compute);
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some(gpu) = self.direct_root_uav_gpu(list, address, writes) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return None;
            };
            if self.root_cache[side].needs_u64(param, gpu) {
                // SAFETY: an open list; the address is in a live buffer.
                unsafe {
                    if compute {
                        list.list.SetComputeRootUnorderedAccessView(param, gpu);
                    } else {
                        list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                    }
                }
                list.mark_d3d_cmd();
            }
            return Some(Some(gpu));
        }
        let (index, _) = self.resolve_heap_root_view(list, address, true, true, writes)?;
        let (_, Some(host)) = self.bound_heap(0)? else {
            return None;
        };
        let handle = host.gpu_handle(index);
        if self.root_cache[side].needs_u64(param, handle.ptr) {
            // SAFETY: an open list; the slot is in the bound view heap.
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
            list.mark_d3d_cmd();
        }
        Some(None)
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). False
    /// if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let Some((index, _)) = self.resolve_heap_root_view(list, address, false, biased, false)
        else {
            return false;
        };
        let Some((_, Some(host))) = self.bound_heap(0) else {
            return false;
        };
        let handle = host.gpu_handle(index);
        if self.root_cache[usize::from(compute)].needs_u64(param, handle.ptr) {
            // SAFETY: an open list; the slot is in the bound view heap.
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
            list.mark_d3d_cmd();
        }
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let (heap, Some(host)) = self.bound_heap(0)? else {
            return None;
        };
        let gpu = host.strides_gpu()?;
        // Stride buffers have aligned GPU addresses. Tag the list key so it
        // is distinct from aligned guest resource pointers.
        if !list.first_use(gpu as usize | 1) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        let frame = crate::frame::current();
        if host.buffer_frame.load(Ordering::Relaxed) == frame
            || host.buffer_frame.swap(frame, Ordering::Relaxed) == frame
        {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(at, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host().filter(|h| h.strides_gpu() == Some(gpu)).map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                shadow.refresh(list, from, to - from);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        let _ = self.heap_textures(list, heap, host, None);
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }

    /// The GPU address of the bound view heap's stride/kind table without
    /// running the bindless heap buffer/texture sweep (for shaders that only
    /// inspect descriptors already mirrored via their descriptor tables).
    fn heap_strides(&self, list: &HostList) -> Option<u64> {
        let (_, Some(host)) = self.bound_heap(0)? else {
            return None;
        };
        let gpu = host.strides_gpu()?;
        // Tag bit 1 (distinct from `heap_buffers`'s `| 1` and aligned guest pointers).
        if list.first_use(gpu as usize | 2)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// Ensures textures claimed by background copy-queue uploads
    /// (`PORTSIDE_UPLOAD_AHEAD=1`) or deferred behind the `neutral()` gray
    /// stand-in (`PORTSIDE_SHOW_AFTER=1` / `shows_other`) have finished
    /// uploading and flipped to their real descriptors before a one-shot
    /// decoration bake draw samples them.
    fn flush_for_bake(
        &self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) {
        static RESCUED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
        let drained = crate::texture::ahead::drain();
        let mut settled = false;
        let mut flipped = 0usize;
        for _ in 0..4 {
            let need_settle = host.needs_gpu_settle_for_bake();
            if need_settle {
                settled = true;
                crate::host::settle_for_fence();
            }
            flipped += host.texture_views_remade();
            flipped += host.texture_slots_flip();
            if !need_settle || !host.needs_gpu_settle_for_bake() {
                break;
            }
        }
        let pending = host.take_pending_list_flips();
        let mut promoted = 0usize;
        if !pending.is_empty() {
            let this_list = (std::ptr::from_ref(list) as usize, list.epoch());
            for item in pending {
                let (origin, index, handle, key) = (item.origin, item.index(), item.handle(), item.key());
                if !host.slot_still_at(handle, key) {
                    continue;
                }
                let Some(view) = crate::descriptor::view(handle) else {
                    continue;
                };
                if let View::Placed(_, resource, desc) = &view {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                    if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                        host.restore_pending_list_flip(item);
                        continue;
                    }
                }
                if sync.is_some() || origin != this_list {
                    let placed = crate::descriptor::host::placed_texture(&view);
                    if let Some(&View::Shader(resource, _)) = placed.as_ref().or(Some(&view)) {
                        let resource = resource as This;
                        let texture = crate::resource::host_resource(resource);
                        let title_fills = texture.is_some_and(crate::texture::title_written);
                        let first = match (&placed, &view) {
                            (Some(_), View::Placed(_, _, desc)) => crate::resource::first_mip(desc),
                            _ => 0,
                        };
                        if let (Some(sync), Some(copy)) = (sync.as_deref_mut(), crate::resource::host_copy(resource)) {
                            sync.keep.push(copy);
                        }
                        if title_fills
                            && !crate::texture::ahead::there(resource)
                            && (sync.is_some() || !crate::texture::unchanged(resource, first))
                        {
                            let was_staged = crate::texture::is_staged(resource);
                            let _ = crate::residency::take_staging_deferred();
                            readable_srv(list, &view);
                            let failed = crate::residency::take_staging_deferred() || crate::residency::upload_refused();
                            if !was_staged {
                                crate::texture::unstage(resource);
                            }
                            if failed {
                                host.restore_pending_list_flip(item);
                                continue;
                            }
                        }
                    }
                }
                if let Some(sync) = sync.as_deref_mut() {
                    sync.publish.push((index, handle, key));
                } else {
                    let _ = host.mirror(index, handle, true);
                }
                promoted += 1;
            }
        }
        if drained > 0 || settled || flipped > 0 || promoted > 0 {
            let n = RESCUED[0].fetch_add(1, Ordering::Relaxed) + 1;
            let all_drained = RESCUED[1].fetch_add(drained as u64, Ordering::Relaxed) + drained as u64;
            let all_flipped = RESCUED[2].fetch_add(flipped as u64, Ordering::Relaxed) + flipped as u64;
            let all_promoted = RESCUED[3].fetch_add(promoted as u64, Ordering::Relaxed) + promoted as u64;
            if n.is_power_of_two() {
                tracing::info!(
                    frame = crate::frame::current(),
                    flushes = n,
                    drained_ahead = all_drained,
                    flipped = all_flipped,
                    promoted_from_lists = all_promoted,
                    settled,
                    "flushed deferred texture stand-ins before decoration bake"
                );
            }
        }
    }

    /// Whether a graphics draw is a one-shot texture compositor / decoration
    /// bake whose bindless texture inputs must be flushed and up to date
    /// before recording the draw. Matches known bake pixel/geometry shaders
    /// and structurally detects depth-less 4+ MRT square atlas bakes
    /// (`>= 512x512`) so unseen NPC/head/clothing shader permutations never
    /// bake `neutral()` or `null` stand-ins into permanent ped textures.
    #[inline]
    fn is_bake_draw(&self, p: &HostPipeline) -> bool {
        p.is_bake_shader || (self.depth == 0 && self.targets.len() >= 4 && self.targets_square_512)
    }

    /// The title slots a draw of the title's bake can pick textures from.
    ///
    /// The bake programs (`PS_BakeDecorations_*`, `PS_DecorationBlend_*`,
    /// from their native code) name no texture in a table: the skin's own
    /// texture is the heap slot at byte 0x20 of the constants at table 1,
    /// and each decoration's textures are slots named in its record of the
    /// structured buffer at table 1 (304 bytes a record), the records from
    /// the one the constants hold at 0x78 to the one at 0x7c. So: every
    /// word of the draw's constants (root and table) and of the records of
    /// its buffers that is the number of a slot holding a texture view. The
    /// records of a buffer are those the constants' words at 0x78 and 0x7c
    /// name when they make a range of a few records inside it; else its
    /// first 64 KiB. A word that is a slot number by chance costs one look
    /// at that texture's memory (and its upload if the card's copy is not
    /// what that memory holds).
    fn bake_sources(&self, p: &HostPipeline, heap: &crate::descriptor::Heap) -> Vec<u32> {
        const MOST_BYTES: u64 = 64 << 10;
        let read = |address: u64, len: u64, words: &mut Vec<u32>| {
            let mut bytes = vec![0u8; (len.min(MOST_BYTES) as usize) & !3];
            if !bytes.is_empty() && crate::host::read_into(address as *const u8, &mut bytes) {
                words.extend(bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])));
            }
        };
        let roots = self.roots_ref(false);
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = roots.get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut words = Vec::new();
        // (Vertex or mesh stage, then the pixel stage: the one that samples.)
        let last = p.stages.len().saturating_sub(1);
        for (i, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            // Constants first: they say which records the buffers' are.
            let mut range = None;
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Cbv) {
                let Some(View::Constant(address, size)) = entry(u.slot, u.table_offset_dwords) else {
                    continue;
                };
                let from = words.len();
                read(address, u64::from(size), &mut words);
                range = bake_record_range(&words[from..]).or(range);
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Constants) {
                if let Some(Root::Constants(constants)) = roots.get(usize::from(u.slot)) {
                    words.extend_from_slice(constants);
                }
            }
            // The pixel stage's buffers alone: a mesh stage's are vertices and
            // meshlets, whose small integers would name slots by the hundred.
            if i != last {
                continue;
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Srv) {
                let Some((address, len)) = entry(u.slot, u.table_offset_dwords)
                    .as_ref()
                    .and_then(crate::descriptor::host::buffer_range)
                else {
                    continue;
                };
                let stride = u64::from(u.stride);
                match range {
                    Some((first, end)) if stride > 0 && u64::from(end) * stride <= len => {
                        let at = u64::from(first) * stride;
                        read(address + at, u64::from(end - first) * stride, &mut words);
                    }
                    _ => read(address, len, &mut words),
                }
            }
        }
        // (Not a null view: slot 1 and others hold views of no resource,
        // which small numbers among the words name all the time; they were
        // the "failed" sources of the first runs, 588 of 3,720.)
        bake_candidates(words, |w| {
            heap.handle(w).and_then(crate::descriptor::view).as_ref().is_some_and(|view| {
                crate::descriptor::host::is_texture_view(view) && !matches!(view, View::Shader(0, _))
            })
        })
    }

    /// Before a draw of the title's bake: every slot it can pick a texture
    /// from ([`State::bake_sources`]) shows that texture as title memory
    /// holds it now, whatever the pass over the queue got to. That pass
    /// serves due slots newest write first within a budget, refuses new
    /// host copies while the card has no room (and holds such slots back
    /// for about four seconds), and does not look at a slot it served
    /// before unless something told of a change: a bake that ran with one
    /// of its sources missed baked that slot's stand-in (another texture of
    /// the same kind, `PORTSIDE_KEEP_SHOWN`) or the texture's old bytes, for
    /// good. Here, a source whose host slot is not made from its present
    /// view, or whose host copy was not filled from the bytes its memory
    /// holds now (`crate::texture::unchanged`), is uploaded on `list` (the
    /// bake's own, run before the bake) whatever the card's room and the
    /// pass's budget, and published with the others in `sync`. Returns
    /// the counts for the line ([`BAKE_SOURCES`]). `PORTSIDE_BAKE_SOURCES=0`:
    /// not done (only the pass, as before).
    fn bring_bake_sources(
        &self,
        list: &HostList,
        p: &HostPipeline,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        sync: &mut BakeSync,
    ) -> Option<[u64; BAKE_SOURCE_COUNTS]> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("PORTSIDE_BAKE_SOURCES").is_none_or(|v| v != "0")) {
            return None;
        }
        let mut n = [0u64; BAKE_SOURCE_COUNTS];
        n[0] = 1;
        for index in self.bake_sources(p, heap) {
            let Some(handle) = heap.handle(index) else { continue };
            let Some((view, key)) = host.prepare_bake_slot(index, handle) else { continue };
            n[1] += 1;
            let placed = crate::descriptor::host::placed_texture(&view);
            let resource = match placed.as_ref().or(Some(&view)) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => continue,
            };
            let mut first = 0;
            if let View::Placed(false, desc_words, desc) = &view {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(desc_words, first).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    // Not there (yet): what the console reads there is no
                    // texture either.
                    n[6] += 1;
                    continue;
                }
            }
            let shown = host.texture_slot_made_from(index, handle);
            // Zero-copy castable R9G9B9E5 alias: avoid allocating a duplicate
            // host copy for `resource`; `readable` transitions the source directly.
            if crate::resource::castable_alias_source(resource).is_some() {
                readable_srv(list, &view);
                n[if shown { 2 } else { 5 }] += 1;
                if !shown {
                    sync.publish.push((index, handle, key));
                }
                continue;
            }
            let had_copy = crate::resource::made_copy(resource).is_some();
            let Some(texture) = crate::resource::host_resource(resource) else {
                // The host refused it (its creation failed).
                n[8] += 1;
                bake_source_failed(index, &view, "the host has no copy of it (refused)");
                continue;
            };
            // A view placed in the memory of a texture the host writes, in
            // another format (`crate::resource::alias_of`): `readable`
            // copies that texture's texels into it on the host, no upload.
            // (Lighting tables read as R9G9B9E5: 6 to 13 sources a run were
            // counted as failed for want of an upload.)
            if crate::resource::is_aliased(resource) {
                readable_srv(list, &view);
                n[if shown { 2 } else { 5 }] += 1;
                if !shown {
                    sync.publish.push((index, handle, key));
                }
                continue;
            }
            if !crate::texture::title_written(texture) || crate::texture::host_wrote(resource as usize) {
                // A texture the host renders to, writes or copied into: its
                // contents are the host's own; the slot only has to show it.
                if shown {
                    n[2] += 1;
                } else {
                    n[5] += 1;
                    sync.publish.push((index, handle, key));
                }
                continue;
            }
            if shown && crate::texture::unchanged(resource, first) {
                n[2] += 1;
                continue;
            }
            // Why it is not what the bake must read: the slot shows
            // another view; the texture has no host copy yet; its host copy
            // holds other bytes than its memory now.
            n[if !shown { 3 } else if !had_copy { 4 } else { 7 }] += 1;
            // The pass recorded its upload on this list already (with
            // `BAKING`: read exactly at submission): nothing more to do.
            if crate::texture::upload_listed(list, resource, first) {
                sync.publish.push((index, handle, key));
                continue;
            }
            let was_staged = crate::texture::is_staged(resource);
            let _ = crate::residency::take_staging_deferred();
            crate::texture::UPLOAD_STAGED.set(false);
            readable_srv(list, &view);
            let why = if crate::residency::take_staging_deferred() {
                Some("its staging buffer was deferred")
            } else if crate::residency::upload_refused() {
                Some("uploads are refused for a moment after the host ran out of memory")
            } else if !crate::texture::UPLOAD_STAGED.get() {
                Some("no upload was recorded (no console layout, an XOR mode, or no staging buffer)")
            } else {
                None
            };
            if !was_staged {
                crate::texture::unstage(resource);
            }
            if let Some(why) = why {
                n[8] += 1;
                bake_source_failed(index, &view, why);
                continue;
            }
            if let Some(copy) = crate::resource::host_copy(resource) {
                sync.keep.push(copy);
            }
            sync.publish.push((index, handle, key));
        }
        Some(n)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. For decoration bakes, uploads run synchronously
    /// on a dedicated internal command list and descriptors are published only
    /// after the GPU copy finishes so concurrent `PORTSIDE_THIN=1` lists can
    /// never submit a bake draw ahead of its texture uploads.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let is_bake = bake_ms > 0 && self.is_bake_draw(p);
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.load(Ordering::Relaxed) != frame
            && FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        if !is_bake && !(first && early_ms > 0) {
            return;
        }
        let Some((heap, Some(host))) = self.bound_heap(0) else {
            return;
        };
        if is_bake {
            let began = std::time::Instant::now();
            let mut bake_slot = BAKE_UPLOAD.lock().unwrap_or_else(|e| e.into_inner());
            let gpu = crate::host::host();
            if bake_slot.is_none()
                && let Some(gpu) = gpu
            {
                match gpu.new_list() {
                    Ok(upload_list) => *bake_slot = Some(BakeList(upload_list)),
                    Err(e) => tracing::warn!(error = %e, "no host list for synchronous bake uploads"),
                }
            }
            let exact = bake_exact();
            if let (Some(gpu), Some(BakeList(bake_list))) = (gpu, bake_slot.as_ref()) {
                let mut sync = BakeSync { publish: Vec::new(), keep: Vec::new() };
                crate::texture::BAKING.set(exact);
                self.flush_for_bake(bake_list, host, Some(&mut sync));
                let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
                let run_pass = left > 0
                    && (first
                        || !exact
                        || {
                            let (writes, noted) = host.texture_news();
                            noted || BAKE_SERVED.load(Ordering::Relaxed) != writes + 1
                        });
                let mut served = false;
                if run_pass {
                    let n = EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
                        tracing::info!(
                            frame,
                            bakes = n,
                            queued_at_the_last_pass = slots,
                            due_at_the_last_pass = due,
                            uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                            "a draw of the title's decoration bake: textures picked by index are uploaded synchronously first (PORTSIDE_BAKE_TEXTURES_MS=0: not)"
                        );
                    }
                    BAKE_SERVED.store(0, Ordering::Relaxed);
                    PASS_BUDGET.set(Some((left, 2 << 30, true)));
                    served = self.heap_textures(bake_list, heap, host, Some(&mut sync));
                    PASS_BUDGET.set(None);
                }
                // Whatever the pass got to: the slots this very draw picks
                // from are what title memory holds (still uploading with
                // `BAKING`, on the bake's own list).
                if let Some(n) = self.bring_bake_sources(bake_list, p, heap, host, &mut sync) {
                    note_bake_sources(frame, n);
                }
                crate::texture::BAKING.set(false);
                if bake_list.has_recorded_work() {
                    bake_list.close();
                    gpu.execute_sync_internal(bake_list);
                    bake_list.reset();
                } else if !sync.publish.is_empty() {
                    crate::host::settle_for_fence();
                }
                for (index, handle, key) in sync.publish {
                    let _ = host.publish_uploaded_slot(index, handle, key);
                }
                host.texture_views_remade();
                host.texture_slots_flip();
                drop(sync.keep);
                if run_pass && served && exact {
                    BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
                }
                BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
                return;
            }
            // Fallback when no host GPU list can be created (e.g. headless tests).
            crate::texture::BAKING.set(exact);
            self.flush_for_bake(list, host, None);
            crate::texture::BAKING.set(false);
            let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
            if left == 0 {
                return;
            }
            if !first && exact {
                let (writes, noted) = host.texture_news();
                if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                    return;
                }
            }
            EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed);
            PASS_BUDGET.set(Some((left, 2 << 30, true)));
            crate::texture::BAKING.set(exact);
            let _ = self.heap_textures(list, heap, host, None);
            crate::texture::BAKING.set(false);
            PASS_BUDGET.set(None);
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
            return;
        }
        let budget = if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        EARLY_TEXTURE_PASSES[0].fetch_add(1, Ordering::Relaxed);
        PASS_BUDGET.set(Some((budget.0, budget.1, false)));
        let _ = self.heap_textures(list, heap, host, None);
        PASS_BUDGET.set(None);
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `PORTSIDE_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("PORTSIDE_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `PORTSIDE_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("PORTSIDE_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return true;
        }
        /// Marks this thread as the pass's while it runs
        /// (`crate::descriptor::IN_TEXTURE_PASS`).
        struct InPass(bool);
        impl Drop for InPass {
            fn drop(&mut self) {
                crate::descriptor::IN_TEXTURE_PASS.set(self.0);
            }
        }
        let _in_pass = InPass(crate::descriptor::IN_TEXTURE_PASS.replace(true));
        // The title's writes left to the slots' locks (`PORTSIDE_MIRROR_OWE=1`)
        // are in the queue before it is looked at. (Not in a bake's pass,
        // which makes what it makes for the bake's own list: those were made
        // where the bake's calls began to be translated.)
        if !crate::texture::BAKING.get() {
            host.settle_owed();
        }
        let entered = std::time::Instant::now();
        let memory = crate::host::host().and_then(|h| h.video_memory());
        // `PORTSIDE_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("PORTSIDE_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                if crate::residency::limited_host_ram() {
                    base.min(128 << 20)
                } else {
                    base
                }
            }
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.load(Ordering::Relaxed) != frame
            && FRAME.swap(frame, Ordering::Relaxed) != frame
        {
            SPENT.store(0, Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let mut room = crate::resource::room(memory);
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        let baking = crate::texture::BAKING.get();
        before(0, || {
            // Room again: the slots held back while the card was full are
            // due now (`full_card_pass`).
            if room {
                host.texture_slots_room(frame);
            }
            // Slots whose texture's memory the runtime mapped, unmapped or
            // wrote since the last pass are due again.
            host.texture_slots_remapped(frame);
            if baking {
                host.texture_slots_bake_written(frame);
            }
            host.texture_slots_short(frame);
        });
        before(1, || {
            // The slots of textures whose first level with memory (levels
            // on demand), or whose host copy for one with more levels,
            // changed since the last pass are made again from it; those
            // whose new view's upload has run are made from that.
            host.texture_views_remade();
            host.texture_slots_flip();
        });
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            before(0, || host.texture_slots_waiting(frame));
        }
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        // (And what the queue knew of each, `known`: see `Tells`.)
        let (mut due, mut known, census) =
            before(2, || host.texture_slots_due_known(frame, if baking { 1 << 16 } else { 4096 }));
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            before(2, || {
                let taken: std::collections::HashSet<u32> = due.iter().map(|&(index, _)| index).collect();
                static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
                let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
                let (ahead, ahead_known, _) = host.texture_slots_due_known(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
                for (slot, knew) in ahead.into_iter().zip(ahead_known) {
                    if !taken.contains(&slot.0) {
                        due.push(slot);
                        known.push(knew);
                    }
                }
            });
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`PORTSIDE_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        let most = (4000 / took).clamp(16, 256);
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("PORTSIDE_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `PORTSIDE_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("PORTSIDE_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let (per_frame, span) = if catchup && on_time >= 1024 { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        // Apply the shared frame ceiling after early-pass and catch-up budgets.
        // A bake samples its inputs immediately and cannot retry that draw.
        let bytes_at_most = if required || asked.is_some() {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                crate::residency::pressured(),
                crate::residency::critical_commit(),
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            )
        };

        // A frame's runs of the pass (its own and the early ones, not those
        // before a bake) within `PORTSIDE_TEXSPK_PASS_MS` together
        // ([`texspk_pass_ms`]).
        let frame_pass = !required && !baking && sync.is_none();
        let span = match texspk_pass_ms() {
            Some(cap) if frame_pass => {
                if PASS_FRAME.swap(frame, Ordering::Relaxed) != frame {
                    PASS_FRAME_NANOS.store(0, Ordering::Relaxed);
                }
                pass_span_left(span, cap, PASS_FRAME_NANOS.load(Ordering::Relaxed))
            }
            _ => span,
        };
        let began = std::time::Instant::now();
        HEAP_TEXTURE_REST[7].fetch_add(began.duration_since(entered).as_nanos() as u64, Ordering::Relaxed);
        // The frame's pass, the early one, or the one before a bake.
        let kind = match PASS_BUDGET.get() {
            None => 0,
            Some((_, _, false)) => 1,
            Some((_, _, true)) => 2,
        };
        HEAP_TEXTURE_PASSES[kind].fetch_add(1, Ordering::Relaxed);
        if sync.is_none() {
            BAKE_SERVED.store(0, Ordering::Relaxed);
        }
        let mut served = true;
        let mut tells = Tells { host, told: Vec::with_capacity(Tells::BATCH), hold: None };
        use crate::descriptor::host::Told;
        for ((index, write), knew) in due.into_iter().zip(known) {
            // (The last slot's blurred making ends here.)
            if tells.hold.take().is_some() {
                crate::resource::set_tail(None);
            }
            let at_time = began.elapsed() > span;
            if at_time || SPENT.load(Ordering::Relaxed) >= bytes_at_most {
                HEAP_TEXTURE_PASSES[if at_time { 6 } else { 7 }].fetch_add(1, Ordering::Relaxed);
                served = false;
                break;
            }
            outcome(slot_outcome::TAKEN);
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `PORTSIDE_HEAP_RECHECK=0`: uploaded once, as before.
            // One found changed by such a look is looked at in the next frame
            // again: the textures left that change unnoticed are ones the
            // title paints all the time through another view of their pages
            // (all their blocks are shown at other addresses too), and each
            // was shown four frames late, over and over.
            let mut again_in = RECHECK_FRAMES[0];
            // What the queue knew of it when the slots due were taken, while
            // its marks say it holds the write handed out still; else (or with
            // `PORTSIDE_QUEUE_BATCH=0`) asked now.
            let checked = match knew {
                knew if queue_batch() && host.texture_slot_write(index) == Some(write) => knew,
                _ => rest(0, || host.texture_slot_checked(index)),
            };
            if let Some((at, len, print, looks, uploaded)) = checked {
                let looked = timed(0, || crate::texture::fingerprint(at, len));
                if looked == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    outcome(slot_outcome::UNCHANGED);
                    tells.tell(index, write, match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                        Some(wait) => Told::Recheck(frame + wait, (at, len), print, looks + 1, uploaded),
                        None => Told::Done(None),
                    });
                    continue;
                }
                if recheck_soon() {
                    again_in = 1;
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    // Whether its pages are the title's at other addresses
                    // too: what is written there is told of there alone.
                    let elsewhere = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    tracing::warn!(
                        first_level = first,
                        blocks_shown_elsewhere = elsewhere.len(),
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            let mut there = None;
            let sync_bake = sync.is_some();
            // Read the 3-word descriptor header once and filter out non-view /
            // stale / non-texture slots BEFORE `mapped_bytes()`, residency
            // checks, and `host.mirror()` / `texture_slot_show_after()`.
            let handle = heap.handle(index);
            let words = handle.map(|h| {
                // SAFETY: a descriptor slot in title memory.
                unsafe { (h as *const [u32; 3]).read_unaligned() }
            });
            let held = rest(1, || {
                let w = words?;
                if w[0] != crate::descriptor::VIEW_TAG {
                    return None;
                }
                crate::descriptor::view_from_words(w)
            });
            if held
                .as_ref()
                .is_none_or(|v| !crate::descriptor::host::is_texture_view(v))
            {
                if held.is_none()
                    && !sync_bake
                    && !host.shows_none(index)
                    && let Some((h, w)) = handle.zip(words)
                {
                    let _ = host.mirror_words(index, h, w, true);
                }
                outcome(slot_outcome::NOTHING);
                HEAP_TEXTURE_NOTHING[1].fetch_add(1, Ordering::Relaxed);
                tells.tell(index, write, Told::Done(None));
                continue;
            }
            if let Some(View::Placed(false, resource, desc)) = &held {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(desc);
                let len = crate::resource::placed_bytes_from(resource, first).unwrap_or(1);
                let mapped = timed(1, || crate::texture::mapped_bytes(address as *const u8, len as usize));
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    outcome(slot_outcome::AWAY);
                    // Streamed out: what the slot showed is let go.
                    rest(0, || host.texture_slot_gone(index));
                    tells.tell(index, write, Told::Later(frame, most));
                    continue;
                }
                rest(0, || host.texture_slot_here(index));
                there = Some(mapped);
                if mapped < len {
                    if mapped <= rest(0, || host.texture_slot_mapped(index)) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        outcome(slot_outcome::NO_MORE);
                        tells.tell(index, write, Told::Later(frame, most));
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(&View::Shader(object, _)) = held.as_ref() {
                if !crate::resource::title_fills(object as This) {
                    outcome(slot_outcome::NOTHING);
                    HEAP_TEXTURE_NOTHING[0].fetch_add(1, Ordering::Relaxed);
                    tells.tell(index, write, Told::Done(None));
                    continue;
                }
                // Early exit for already-staged (table-read) textures BEFORE
                // residency checks, `host.mirror()`, `texture_slot_show_after()`,
                // and `readable()`: draws reading it through tables upload and
                // check it at every submission.
                if !sync_bake && rest(6, || crate::texture::is_staged(object as This)) {
                    if let Some((h, w)) = handle.zip(words)
                        && !host.texture_slot_made_from(index, h)
                    {
                        let _ = host.mirror_words(index, h, w, true);
                    }
                    HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                    outcome(slot_outcome::TABLED);
                    tells.tell(index, write, Told::Done(None));
                    continue;
                }
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `PORTSIDE_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            if !room {
                let made_from =
                    rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle)));
                // `PORTSIDE_HELD_BLUR` (`crate::resource::held_blur`): what of
                // the texture is on the card already. A host copy with the
                // levels this view shows takes no more room to show; one
                // with fewer is shown blurred (a slot made from it goes on
                // showing it); a texture with none is given a copy of its
                // smallest levels. Until the card has room again.
                let texture = if crate::resource::held_blur() { rest(1, || blur_texture(held.as_ref())) } else { None };
                let short = texture.and_then(|(texture, first)| crate::resource::copy_short(texture, first));
                let has_its_texture = (reupload_when_full() && made_from && short != Some(true)) || short == Some(false);
                if !has_its_texture {
                    let tail = match (texture, short) {
                        (Some(_), Some(true)) if made_from => None,
                        (Some((texture, _)), Some(true)) => Some((texture, 0)),
                        (Some((texture, first)), None) => {
                            rest(1, || crate::resource::tail_base(texture, first)).map(|base| (texture, base))
                        }
                        _ => None,
                    };
                    if let Some(tail) = tail {
                        HEAP_TEXTURES_BLURRED.fetch_add(1, Ordering::Relaxed);
                        crate::resource::set_tail(Some(tail));
                        tells.hold = Some(frame + most);
                    } else {
                        refused += 1;
                        outcome(slot_outcome::HELD);
                        if full_card_pass() {
                            // Held back for the frames of about four seconds
                            // (`most`), or until the card has room; the pass
                            // goes on, within a count that bounds one pass.
                            tells.tell(index, write, Told::Held(frame + most));
                            if refused > 1024 {
                                break;
                            }
                        } else if refused > 256 {
                            break;
                        }
                        continue;
                    }
                }
            }
            if !room && tells.hold.is_none() {
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            // Gate new host texture creation / staging on commit reserve after
            // `mapped == 0` reclamation (`texture_slot_gone`) has run, and
            // before mirroring a slot to an unuploaded texture.
            if !rest(6, || crate::residency::admit_texture_pass(required)) {
                served = false;
                break;
            }
            // A slot that shows the texture by an earlier view of it (one
            // from another level) goes on doing so until the upload of what
            // the new one shows has run.
            let shows_other = !baking
                && !sync_bake
                && crate::resource::held_only()
                && rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle)));
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let late = !shows_other
                && !baking
                && !sync_bake
                && crate::descriptor::host::show_after()
                && rest(1, || heap.handle(index).is_some_and(|handle| !host.texture_slot_made_from(index, handle)));
            let (view, bake_key) = timed(6, || {
                if sync_bake {
                    match heap.handle(index).and_then(|handle| host.prepare_bake_slot(index, handle)) {
                        Some((view, key)) => (Some(view), Some(key)),
                        None => (None, None),
                    }
                } else if shows_other || late {
                    // The view read at the start of this slot's turn (read
                    // again, the views' table was asked twice a slot).
                    (held.clone(), None)
                } else {
                    (heap.handle(index).and_then(|handle| host.mirror(index, handle, true)), None)
                }
            });
            // (`nothing`: the slot has nothing to bring up to date.)
            let at_once = |nothing: bool| {
                if (late || bake_key.is_some()) && let Some(handle) = heap.handle(index) {
                    HEAP_TEXTURE_NOTHING[3].fetch_add(u64::from(nothing), Ordering::Relaxed);
                    shown(0, || {
                        let _ = host.mirror(index, handle, true);
                    });
                }
            };
            let placed = timed(6, || view.as_ref().and_then(crate::descriptor::host::placed_texture));
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once(true);
                    outcome(slot_outcome::NOTHING);
                    HEAP_TEXTURE_NOTHING[1].fetch_add(1, Ordering::Relaxed);
                    tells.tell(index, write, Told::Done(None));
                    continue;
                }
            };
            let alias_source = crate::resource::castable_alias_source(resource);
            let host_target = alias_source
                .as_ref()
                .map_or(resource, |(source, _)| source.get());
            let texture = timed(5, || crate::resource::host_resource(host_target));
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            let title_fills = rest(6, || texture.is_some_and(crate::texture::title_written));
            if !title_fills {
                at_once(true);
                // a render target, a depth or unordered access texture: the host's own
                outcome(slot_outcome::NOTHING);
                HEAP_TEXTURE_NOTHING[2].fetch_add(1, Ordering::Relaxed);
                tells.tell(index, write, Told::Done(None));
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = rest(6, || crate::texture::is_staged(resource));
            if tabled && !sync_bake {
                if (shows_other || late)
                    && let Some((h, w)) = handle.zip(words)
                {
                    let _ = host.mirror_words(index, h, w, true);
                }
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                outcome(slot_outcome::TABLED);
                tells.tell(index, write, Told::Done(partly.map(|mapped| (frame + 1, mapped))));
                continue;
            }
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let same = !tabled && timed(2, || crate::texture::unchanged(resource, first));
            if same {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                outcome(slot_outcome::SAME);
                if let (Some(sync), Some(key), Some(handle)) = (sync.as_deref_mut(), bake_key, heap.handle(index)) {
                    if let Some(copy) = crate::resource::host_copy(resource) {
                        sync.keep.push(copy);
                    }
                    sync.publish.push((index, handle, key));
                } else {
                    if shows_other && let Some(handle) = heap.handle(index) {
                        shown(2, || {
                            let _ = host.mirror(index, handle, true);
                        });
                    }
                    // Its bytes are in, or on the way there in a list before.
                    if late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource) {
                        if let Some(handle) = heap.handle(index) {
                            shown(1, || host.texture_slot_show_after(list, index, handle));
                        }
                    } else {
                        at_once(false);
                    }
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = rest(2, || {
                    let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                    memory.map(|(at, len)| (at, len, crate::texture::fingerprint(at, len)))
                });
                tells.tell(index, write, match memory {
                    Some((at, len, print)) => Told::Recheck(frame + again_in, (at, len), print, 0, frame),
                    None => Told::Done(again),
                });
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            let ahead = if late && !tabled && texture.is_some_and(crate::pool::fresh) {
                rest(3, || {
                    crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
                })
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                rest(3, || {
                    if let Some(handle) = heap.handle(index) {
                        host.texture_slot_show_ahead(job, index, handle);
                    }
                    if let Taken::New(job) = ahead {
                        crate::texture::ahead::send(job);
                    }
                });
            }
            if ahead.is_none() && crate::residency::upload_refused() {
                served = false;
                break;
            }
            let late = late && ahead.is_none();
            let _ = crate::residency::take_staging_deferred();
            if let Some(view) = &view
                && ahead.is_none()
            {
                // (What was found mapped of it a moment ago is not asked
                // again, unless the host copy may need more.)
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                timed(3, || readable_srv(list, view));
                crate::texture::PICKING.set(None);
            }
            // A failed or deferred staging allocation leaves this slot due.
            // Publishing it or marking it served would lose the only retry for
            // some materials.
            if ahead.is_none()
                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
            {
                served = false;
                break;
            }
            if let (Some(sync), Some(key), Some(handle)) = (sync.as_deref_mut(), bake_key, heap.handle(index)) {
                if let Some(copy) = crate::resource::host_copy(resource) {
                    sync.keep.push(copy);
                }
                sync.publish.push((index, handle, key));
            }
            if shows_other && let Some(handle) = heap.handle(index) {
                shown(2, || host.texture_slot_flip(list, index, handle));
            }
            if late && let Some(handle) = heap.handle(index) {
                shown(1, || host.texture_slot_show_after(list, index, handle));
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
            {
                use windows::core::Interface;
                let raw = texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = rest(6, crate::descriptor::host::device_removed)
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return false;
            }
            let (bytes, whole) = rest(5, || crate::texture::staged(resource, there.is_none())).unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                outcome(slot_outcome::TABLED);
                tells.tell(index, write, Told::Done(again));
                continue;
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            outcome(if ahead.is_some() { slot_outcome::AHEAD } else { slot_outcome::LISTED });
            let memory = rest(2, || {
                let memory = if again.is_none() && heap_recheck() { crate::texture::staged_memory(resource) } else { None };
                memory.map(|(at, len)| (at, len, crate::texture::fingerprint(at, len)))
            });
            rest(6, || crate::texture::unstage(resource));
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = rest(6, || crate::resource::room(crate::host::host().and_then(|h| h.video_memory())));
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            tells.tell(index, write, match memory {
                // Whole and uploaded: looked at again (see above).
                Some((at, len, print)) => Told::Recheck(frame + again_in, (at, len), print, 0, frame),
                None => Told::Done(again),
            });
        }
        if tells.hold.take().is_some() {
            crate::resource::set_tail(None);
        }
        // Told before anything after the loop looks at the queue.
        tells.flush();
        if sync.is_none() && baking && served {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
        let took = began.elapsed().as_nanos() as u64;
        HEAP_TEXTURE_NANOS[4].fetch_add(took, Ordering::Relaxed);
        HEAP_TEXTURE_PASSES[3 + kind].fetch_add(took, Ordering::Relaxed);
        if frame_pass && texspk_pass_ms().is_some() {
            PASS_FRAME_NANOS.fetch_add(took, Ordering::Relaxed);
        }
        served
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        let p = match self.resolve_pipeline_checked() {
            Err(()) => {
                DROPPED.fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                {
                    crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                    self.list_dropped_roots([x, y, z]);
                }
                return;
            }
            Ok(Some(p)) => p,
            Ok(None) => {
                once!(
                    pipeline = format_args!("{:#x}", self.pipeline),
                    "a dispatch without a host pipeline dropped"
                );
                DROPPED.fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                {
                    crate::pipeline::note_drop(self.pipeline as This);
                    self.list_dropped_roots([x, y, z]);
                }
                return;
            }
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if p.is_builder() {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        if p.is_builder() {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !p.is_builder() {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, portside_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.SetComputeRoot32BitConstant(param, threads[0], word) };
                list.mark_d3d_cmd();
                self.root_cache[1].invalidate();
            }
        }
        if p.is_builder() {
            builder_sync(list);
        }
        list.before_gpu_work();
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        list.mark_gpu_cmd();
        let uav_sync = p.uav_write_sync();
        if uav_sync != 0 {
            list.mark_uav_dirty_stage(uav_sync);
            self.clamp_sync.note_stage_write(uav_sync);
        }
        self.buffers_written(true);
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        if let Some(role) = p.ambient_role()
            && crate::ambient::on_for(role)
            && self.ambient(list, p, role)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
            self.root_cache[1].invalidate();
            let cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
            list.mark_uav_dirty_stage(cs);
            self.clamp_sync.note_stage_write(cs);
        }
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, DEPTH, LIGHT, MISS_DEPTH, MISS_LIGHT, MissNote, RADIANCE, Role, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        // Which surfaces the miss program's rays are of (its first root
        // constant): water's reflections are left as they are (the depth
        // here is of what lies under it).
        let layer = match role {
            Role::Miss => t
                .used
                .iter()
                .find(|u| u.root == RootType::Constants)
                .and_then(|u| match self.roots_ref(true).get(usize::from(u.slot)) {
                    Some(Root::Constants(c)) => c.first().copied(),
                    _ => None,
                })
                .unwrap_or(u32::MAX),
            _ => 0,
        };
        // The alpha layer only with PORTSIDE_AMBIENT_SPECULAR_ALPHA=1: its pixels
        // are of transparent surfaces (glass, foam, wakes on water) and the
        // depth read is the opaque one behind them; outdoors on water that is
        // the bottom, the reflected direction is wrong and the estimate dark
        // (play session 2026-11-27: dark patches on the water around a boat).
        // On again by default (2026-11-27): those dark patches were water tiles the tile
        // list had dropped (`PORTSIDE_LOOPS_WAVE`), not this; without it glass in a dark room
        // mirrors the bright sky (run fix2, spectacles 75 s into the opening). `=0`: off.
        static ALPHA_TOO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let alpha_too = *ALPHA_TOO.get_or_init(|| {
            !std::env::var("PORTSIDE_AMBIENT_SPECULAR_ALPHA").is_ok_and(|v| v.trim() == "0")
        });
        // `PORTSIDE_AMBIENT_SPECULAR_LAYERS=<n>[,..]`: those layers (the miss program's first root
        // constant) take the estimate too; each layer value seen is logged once.
        static MORE_LAYERS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
        let more = MORE_LAYERS.get_or_init(|| {
            std::env::var("PORTSIDE_AMBIENT_SPECULAR_LAYERS")
                .unwrap_or_default()
                .split(',')
                .filter_map(|v| v.trim().parse().ok())
                .collect()
        });
        if role == Role::Miss {
            static SEEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.contains(&layer) {
                seen.push(layer);
                tracing::info!(layer, "the reflections' miss program runs for a layer of this number (its first root constant)");
            }
        }
        if role == Role::Miss
            && !(layer == crate::ambient::MISS_OPAQUE
                || (alpha_too && layer == crate::ambient::MISS_ALPHA)
                || more.contains(&layer))
        {
            crate::ambient::note_miss(MissNote::Water);
            return false;
        }
        let Some((_, Some(heap))) = self.bound_heap(0) else {
            return false;
        };
        let entry = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            // A view of a texture the title placed in its memory is a placed
            // record; its host texture is the one placed_texture names (run
            // final-3: the miss program's depth and most of its textures).
            let view = crate::descriptor::view(table + u64::from(offset) * 4)?;
            let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
            let resource = match view {
                View::Shader(r, _) | View::Unordered(r, ..) => r,
                _ => return None,
            };
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { host.GetDesc() };
            Some((desc, heap.gpu_handle((start + offset * 4) / 32), host))
        };
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
            Role::Miss => MISS_LIGHT,
        };
        // Variants of the miss program bind the rays' image and the depth at
        // other places of their tables than the one found first (run
        // final-1: 416 of 472 dispatches had "other tables"): where the
        // usual place has none, the first table entry of that kind that
        // fits (a 2D R11G11B10 image; a 2D 32-bit depth at least its size).
        // A depth-stencil texture's view of its stencil plane (formats
        // X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT, or a 2D view of plane
        // 1) is no depth: the estimate made of it puts every point far away
        // with its normal to the camera (flat floors). Seen in the capture
        // haze2: after the _ReflectiveCaustics variant 34fb51b8a0312e82 the
        // place (0,464) named #6481's stencil plane.
        // (The description's words are D3D12_SHADER_RESOURCE_VIEW_DESC's: its
        // union starts at word 4, so a 2D view's plane is word 6; word 5 is
        // its levels, which run final-3 mistook for the plane.)
        fn stencil_view(view: Option<View>) -> bool {
            let view = view.map(|v| crate::descriptor::host::placed_texture(&v).unwrap_or(v));
            match view {
                Some(View::Shader(_, Some(d))) => {
                    matches!(crate::resource::pc_format(d[0]), 22 | 47) || (d[1] == 4 && d[6] == 1)
                }
                _ => false,
            }
        }
        let stencil_at = |(slot, offset): (u8, u32)| {
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return false;
            };
            stencil_view(crate::descriptor::view(table + u64::from(offset) * 4))
        };
        let depth_like = |d: &D3D12_RESOURCE_DESC| {
            use windows::Win32::Graphics::Dxgi::Common::{
                DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
            };
            d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && matches!(
                    d.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        | DXGI_FORMAT_R24G8_TYPELESS
                        | DXGI_FORMAT_D24_UNORM_S8_UINT
                )
        };
        let scan = |kind: ResourceType, fits: &dyn Fn(&D3D12_RESOURCE_DESC) -> bool| {
            t.used
                .iter()
                .filter(|u| u.kind == kind && u.root == RootType::Table)
                .filter(|u| kind != ResourceType::Srv || !stencil_at((u.slot, u.table_offset_dwords)))
                .filter_map(|u| entry(kind, (u.slot, u.table_offset_dwords)))
                .find(|(desc, _, _)| fits(desc))
        };
        let image = match role {
            Role::Miss => entry(ResourceType::Uav, at).or_else(|| {
                scan(ResourceType::Uav, &|d| {
                    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 26
                })
            }),
            _ => entry(ResourceType::Uav, at),
        };
        let usual_depth = |at: (u8, u32)| {
            if stencil_at(at) {
                static STENCIL: AtomicU64 = AtomicU64::new(0);
                if STENCIL.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::info!(?role, ?at, "stand-in: the depth place names a stencil plane; another depth view of the tables is taken (counted once)");
                }
                None
            } else {
                entry(ResourceType::Srv, at)
            }
        };
        let depth = match role {
            Role::Resolve => usual_depth(DEPTH).or_else(|| {
                let size = image.as_ref().map(|(d, _, _)| (d.Width, d.Height));
                scan(ResourceType::Srv, &|d| depth_like(d) && size == Some((d.Width, d.Height)))
            }),
            Role::Miss => usual_depth(MISS_DEPTH)
                .filter(|(d, _, _)| {
                    image.as_ref().is_some_and(|(i, _, _)| {
                        d.Width.abs_diff(i.Width * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(i.Height) * 2) <= 1
                    })
                })
                .or_else(|| {
                let half = image.as_ref().map(|(d, _, _)| (d.Width, d.Height));
                // The picture's depth: twice the rays' image each way (run
                // final-4: a looser match took another depth texture, which the
                // size check then refused, "another image").
                scan(ResourceType::Srv, &|d| {
                    use windows::Win32::Graphics::Dxgi::Common::{
                        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                        DXGI_FORMAT_R32G8X24_TYPELESS,
                    };
                    depth_like(d)
                        && matches!(
                            d.Format,
                            DXGI_FORMAT_R32_TYPELESS
                                | DXGI_FORMAT_D32_FLOAT
                                | DXGI_FORMAT_R32G8X24_TYPELESS
                                | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        )
                        && half.is_some_and(|(w, h)| {
                            d.Width.abs_diff(w * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1
                        })
                })
            })
            .or_else(|| {
                // In the opening's cutscenes the miss program's own places hold no depth of
                // the picture (its usual place a 1x1 texture; run loops1: no stand-in for 80 s,
                // reflections of the bright sky in dark rooms and on eyes). The picture's
                // depth is still in the frame's table, at a place this program does not read
                // (capture haze2: place 752 of table 0, the depth plane of the depth-stencil
                // target; place 448 its stencil plane). So: every place of that table, the
                // depth-stencil target's depth plane first, then any 32-bit depth of that size.
                use windows::Win32::Graphics::Dxgi::Common::{
                    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                    DXGI_FORMAT_R32G8X24_TYPELESS,
                };
                let (w, h) = image.as_ref().map(|(d, _, _)| (d.Width, d.Height))?;
                let Some(Root::Table(table)) = self.roots_ref(true).first() else { return None };
                let start = match self.ambient_tables.iter().find(|m| m.0 == 0) {
                    Some(m) => m.1,
                    None => self.user_value(true, 0, RootType::Table, 0),
                };
                let probe = |offset: u32| -> Option<(D3D12_RESOURCE_DESC, D3D12_GPU_DESCRIPTOR_HANDLE, &'static ID3D12Resource, bool)> {
                    let view = crate::descriptor::view(table + u64::from(offset) * 4)?;
                    if stencil_view(Some(view.clone())) {
                        return None;
                    }
                    let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
                    let View::Shader(resource, _) = view else { return None };
                    let host = crate::resource::host_resource(resource as This)?;
                    // SAFETY: a live resource.
                    let d = unsafe { host.GetDesc() };
                    let fits = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        && d.Width.abs_diff(w * 2) <= 1
                        && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1;
                    if !fits {
                        return None;
                    }
                    let preferred = matches!(
                        d.Format,
                        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                    );
                    let ok = preferred
                        || matches!(d.Format, DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT);
                    ok.then(|| (d, heap.gpu_handle((start + offset * 4) / 32), host, preferred))
                };
                // Cache the cutscene `Role::Miss` depth-slot offset per `(table, frame)`
                // (and validate the last preferred offset across frames) to avoid
                // linearly scanning 200 slots + 200 COM `GetDesc()` calls every frame.
                static MISS_DEPTH_CACHE: std::sync::Mutex<(u64, u64, u32)> =
                    std::sync::Mutex::new((0, u64::MAX, u32::MAX));
                let frame = crate::frame::current();
                let cached = *MISS_DEPTH_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                if cached.2 != u32::MAX {
                    let same_table_frame = cached.0 == *table && cached.1 == frame;
                    if let Some((d, gpu, host, preferred)) = probe(cached.2)
                        && (same_table_frame || preferred)
                    {
                        if !same_table_frame {
                            *MISS_DEPTH_CACHE.lock().unwrap_or_else(|e| e.into_inner()) =
                                (*table, frame, cached.2);
                        }
                        return Some((d, gpu, host));
                    }
                }
                let mut plain = None;
                for offset in (0..1600u32).step_by(8) {
                    let Some((d, gpu, host, preferred)) = probe(offset) else { continue };
                    let found = (d, gpu, host);
                    if preferred {
                        static WIDE: AtomicU64 = AtomicU64::new(0);
                        if WIDE.fetch_add(1, Ordering::Relaxed) == 0 {
                            tracing::info!(offset, "reflections stand-in: the picture's depth taken from the frame's table, a place the miss program does not read (counted once)");
                        }
                        *MISS_DEPTH_CACHE.lock().unwrap_or_else(|e| e.into_inner()) =
                            (*table, frame, offset);
                        return Some(found);
                    }
                    if plain.is_none() {
                        plain = Some((offset, found));
                    }
                }
                plain.map(|(offset, found)| {
                    *MISS_DEPTH_CACHE.lock().unwrap_or_else(|e| e.into_inner()) =
                        (*table, frame, offset);
                    found
                })
            }),
            Role::Radiance | Role::Air => image,
        };
        let (Some((of, image, image_res)), Some((seen, depth, depth_res))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::NotReady);
                // Once per program: what its tables hold, so one run names
                // the place of the rays' image and of the depth.
                static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if seen.len() < 16 && !seen.contains(&p.name) {
                    seen.push(p.name.clone());
                    let held: Vec<String> = t
                        .used
                        .iter()
                        .filter(|u| u.root == RootType::Table && matches!(u.kind, ResourceType::Uav | ResourceType::Srv))
                        .map(|u| {
                            let at = (u.slot, u.table_offset_dwords);
                            match entry(u.kind, at) {
                                Some((d, _, _)) => format!(
                                    "{:?}{:?} {}x{} f{} dim{}{}",
                                    u.kind,
                                    at,
                                    d.Width,
                                    d.Height,
                                    d.Format.0,
                                    d.Dimension.0,
                                    if stencil_at(at) { " stencil" } else { "" }
                                ),
                                None => format!("{:?}{:?} -", u.kind, at),
                            }
                        })
                        .collect();
                    tracing::info!(program = %p.name, tables = %held.join("; "), "reflections stand-in: a miss program whose rays' image or depth was not found");
                }
            }
            return false;
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if role == Role::Resolve { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        // The miss program's image is of half the picture's size, its depth
        // (32-bit) of the whole.
        let sizes = match role {
            Role::Miss => {
                use windows::Win32::Graphics::Dxgi::Common::{
                    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT,
                    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
                };
                matches!(
                    seen.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_R32_FLOAT
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                ) && seen.Width >= of.Width
                    && seen.Height >= of.Height
                    && seen.Width <= of.Width * 4
            }
            _ => (seen.Width, seen.Height) == (of.Width, of.Height),
        };
        if of.Format.0 != format || !sizes || volume != (role == Role::Air) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::NotReady);
            }
            return false;
        }
        let ran = crate::ambient::after(list, role, &Views {
            image,
            image_resource: Some(image_res),
            depth,
            depth_resource: depth_res.as_raw() as usize,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
            depth_size: [seen.Width as u32, seen.Height],
        });
        if ran {
            list.mark_gpu_cmd();
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::Ran(layer));
            }
        }
        ran
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = self.peek_pipeline() else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for slot in stage
                .root_cbvs
                .iter()
                .chain(&stage.root_srvs)
                .chain(&stage.root_uavs)
                .map(|&(s, _)| s)
                .chain(stage.heap_root_views.iter().map(|&(s, _, _)| s))
            {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `PORTSIDE_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = self.peek_pipeline() else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `PORTSIDE_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let p = self.resolve_pipeline();
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && p.is_some_and(|p| self.prepare_for_pipeline(list, p, false, true))
            && match list.list6() {
                Some(l6) => {
                    self.mesh_scissor(list, true);
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = p {
                        list.ran_indirect(p.pso_raw(), &p.name, crate::host::indirects::DIRECT, x, &self.user);
                    }
                    // (The host takes 65,535 groups in a dimension: more is
                    // undefined there.)
                    if x > 65_535 {
                        once!(x, "a mesh dispatch of more groups than the host takes: cut");
                    }
                    list.before_gpu_work();
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                    list.mark_gpu_cmd();
                    if let Some(p) = p
                        && p.uav_write_sync() != 0
                    {
                        let uav_sync = p.uav_write_sync();
                        list.mark_uav_dirty_stage(uav_sync);
                        self.clamp_sync.note_stage_write(uav_sync);
                    }
                    self.drew(p);
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                None => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// Hashes every title descriptor record referenced by a direct (non-CBV,
    /// non-snapshot) [`TableGroup`] and verifies each slot's made/null status
    /// matches `host` (catching out-of-band `unmake` or external mirror).
    /// Returns `None` if any entry falls outside `heap` or `host`.
    fn hash_direct_group(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        table: u64,
        group: &TableGroup,
    ) -> Option<(u64, bool)> {
        let mut h = RecordHash::default();
        let mut all_synced = true;
        let count = host.count();
        for u in &group.entries {
            let handle = table.checked_add(u64::from(u.table_offset_dwords) * 4)?;
            let index = heap.index(handle)?;
            if index >= count {
                return None;
            }
            // SAFETY: `heap.index(handle)` succeeded, so `handle` is an in-bounds
            // descriptor slot in title memory (`Heap::index` checks `[start, end)`).
            let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            h.add(words);
            let synced = if words[0] == crate::descriptor::VIEW_TAG {
                host.made(index)
            } else {
                !host.made(index)
            };
            if !synced {
                all_synced = false;
            }
        }
        Some((h.0, all_synced))
    }

    fn table_entry_recorded(
        &self,
        list: &HostList,
        u: &UsedResource,
        ctx: DirectReadCtx,
        depth_read: &mut bool,
        mut summary: Option<&mut DirectGroupSummary>,
    ) {
        let Some(&Root::Table(table)) = self.roots_ref(ctx.compute).get(usize::from(u.slot)) else {
            if let Some(s) = summary.as_deref_mut() {
                s.cacheable = false;
            }
            return;
        };
        let Some(handle) = table.checked_add(u64::from(u.table_offset_dwords) * 4) else {
            if let Some(s) = summary.as_deref_mut() {
                s.cacheable = false;
            }
            return;
        };
        let Some((heap, host)) = self.heap_and_host_of(handle) else {
            if let Some(s) = summary.as_deref_mut() {
                s.cacheable = false;
            }
            return;
        };
        let Some(index) = heap.index(handle) else {
            if let Some(s) = summary.as_deref_mut() {
                s.cacheable = false;
            }
            return;
        };
        if let Some(view) = host.mirror(index, handle, true) {
            readable_with_summary(
                list,
                u.kind,
                &view,
                ctx.stores,
                ctx.tested_depth,
                depth_read,
                summary.as_deref_mut(),
            );
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
                if let Some(s) = summary.as_deref_mut() {
                    s.texture_slots.push(index);
                }
            } else {
                host.slot_tabled(index);
            }
            if let Some(s) = summary.as_deref_mut()
                && !host.made(index)
            {
                s.cacheable = false;
            }
        } else if let Some(s) = summary.as_deref_mut()
            && host.made(index)
        {
            s.cacheable = false;
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
        stores: bool,
        tested_depth: usize,
        depth_read: &mut bool,
    ) -> Few<(u8, u32), 16> {
        self.cbv_apart.clear();
        if plan.groups.is_empty() {
            return Few::default();
        }
        let mut fresh = [0u64; 4];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        for group in &plan.groups {
            let slot = group.slot;
            let needs_snapshot = group.has_cbv
                || match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => self
                        .heap_and_host_of(table)
                        .is_some_and(|(heap, host)| group.needs_snapshot(heap, host.count(), table)),
                    _ => false,
                };
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
        }
        let cache_on = ready_once();
        if !plan.direct.is_empty() {
            if !cache_on {
                let ctx = DirectReadCtx { compute, stores, tested_depth };
                for &(g, e) in &plan.direct {
                    let group = &plan.groups[g];
                    if !selected_slot(&fresh, group.slot) {
                        self.table_entry_recorded(list, &group.entries[e], ctx, depth_read, None);
                    }
                }
            } else {
                let uav_cache_on = declare_once_enabled();
                let start_epochs = (list.epoch(), list.gpu_epoch());
                let forgot_seq = crate::descriptor::forgot_seq();
                let frame = crate::frame::current();
                let plan_ptr = std::ptr::from_ref(plan) as usize;
                let flags = u8::from(compute) | (u8::from(stores) << 1);
                let mut direct_hit = [0u64; 4];
                let mut any_direct_miss = false;
                // Only populated when at least one direct group misses (0 allocs on full hit).
                let mut missed: Vec<(usize, DirectTableKey, DirectGroupSummary, (u64, u64))> =
                    Vec::new();
                for (g, group) in plan.groups.iter().enumerate() {
                    if selected_slot(&fresh, group.slot) {
                        continue;
                    }
                    let eligible = g < 256 && (!group.has_uav || uav_cache_on);
                    let mut hit = false;
                    if eligible
                        && let Some(&Root::Table(table)) =
                            self.roots_ref(compute).get(usize::from(group.slot))
                        && let Some((heap, host)) = self.heap_and_host_of(table)
                        && let Some((words_hash, all_synced)) =
                            Self::hash_direct_group(heap, host, table, group)
                    {
                        let key = DirectTableKey {
                            table,
                            plan_ptr,
                            group_idx: g as u16,
                            slot: group.slot,
                            flags,
                            words_hash,
                            list_epoch: start_epochs.0,
                            gpu_epoch: start_epochs.1,
                            tested_depth,
                            heaps: self.heaps,
                            heaps_rebind: self.rebinds.heaps,
                            forgot_seq,
                            frame,
                        };
                        if all_synced && let Some(summary) = self.direct_table_cache.find(&key) {
                            if summary.depth_read {
                                *depth_read = true;
                            }
                            for &(addr, len) in summary.uav_buf_writes.iter() {
                                list.note_shadow_title_write(addr, len);
                            }
                            for &res in summary.uav_tex_writes.iter() {
                                crate::resource::note_written(res as This);
                            }
                            for &idx in summary.texture_slots.iter() {
                                if host.texture_slot_maybe_queued(idx) {
                                    host.texture_slot_tabled(idx, true);
                                }
                            }
                            direct_hit[g / 64] |= 1u64 << (g % 64);
                            hit = true;
                        } else {
                            missed.push((
                                g,
                                key,
                                DirectGroupSummary {
                                    cacheable: true,
                                    ..DirectGroupSummary::default()
                                },
                                start_epochs,
                            ));
                        }
                    }
                    if !hit {
                        any_direct_miss = true;
                    }
                }
                if any_direct_miss {
                    let ctx = DirectReadCtx { compute, stores, tested_depth };
                    let mut direct_hit_valid = true;
                    for &(g, e) in &plan.direct {
                        let group = &plan.groups[g];
                        if selected_slot(&fresh, group.slot) {
                            continue;
                        }
                        if direct_hit_valid
                            && g < 256
                            && (direct_hit[g / 64] & (1u64 << (g % 64))) != 0
                        {
                            continue;
                        }
                        if let Some(slot_entry) = missed.iter_mut().find(|m| m.0 == g) {
                            self.table_entry_recorded(
                                list,
                                &group.entries[e],
                                ctx,
                                depth_read,
                                Some(&mut slot_entry.2),
                            );
                            slot_entry.3 = (list.epoch(), list.gpu_epoch());
                        } else {
                            self.table_entry_recorded(
                                list,
                                &group.entries[e],
                                ctx,
                                depth_read,
                                None,
                            );
                        }
                        if direct_hit_valid && (list.epoch(), list.gpu_epoch()) != start_epochs {
                            direct_hit_valid = false;
                        }
                    }
                    let post_epochs = (list.epoch(), list.gpu_epoch());
                    for (_, mut key, summary, last_epochs) in missed {
                        if summary.cacheable && last_epochs == post_epochs {
                            key.list_epoch = post_epochs.0;
                            key.gpu_epoch = post_epochs.1;
                            self.direct_table_cache.insert(key, summary);
                        }
                    }
                }
            }
        }
        let mut made = Few::default();
        let (mut last_scratch_raw, mut last_scratch_base) = (0usize, 0u64);
        for group in &plan.groups {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries = &group.entries;
            let Some((heap, host)) = self.heap_and_host_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            if group.has_cbv && table_stats() {
                let why = match group.cbv_apart {
                    None => 8,
                    Some(_) if !cbv_apart_on() => 13,
                    Some(_) if group.cbv_computed => 9,
                    Some(_) if !group.indexed.is_empty() => 10,
                    Some((_, span)) if !(1..=64).contains(&span) => 11,
                    Some(_) if group.needs_snapshot(heap, host.count(), table) => 12,
                    Some(_) => 6,
                };
                TABLE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            // Its constant buffers apart, its other views read in the
            // title's own slots as a table without constant buffers is.
            if let Some((k0, span)) = group.cbv_apart
                && cbv_apart_on()
                && !group.cbv_computed
                && group.indexed.is_empty()
                && (1..=64).contains(&span)
                && !group.needs_snapshot(heap, host.count(), table)
            {
                let ctx = DirectReadCtx { compute, stores, tested_depth };
                for u in group.entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    self.table_entry_recorded(list, u, ctx, depth_read, None);
                }
                let mut scratch = (last_scratch_raw, last_scratch_base);
                match self.cbvs_apart(list, heap, host, table, k0, span, &mut scratch) {
                    Some(first) => self.cbv_apart.push((slot, first)),
                    // No room: `bind` drops the draw.
                    None => made.push((slot, u32::MAX)),
                }
                (last_scratch_raw, last_scratch_base) = scratch;
                continue;
            }
            let mut selected: Vec<u32> = if group.indexed.is_empty() {
                Vec::new()
            } else {
                let mut v: Vec<u32> = group
                    .indexed
                    .iter()
                    .map(|index| {
                        let constant = self.user_value(
                            compute,
                            index.constant_slot,
                            RootType::Constants,
                            index.constant_dword,
                        );
                        // The shader adds i32 byte offsets and shifts by 5.
                        index.byte_offset.wrapping_add(constant << index.shift) / 32
                    })
                    .collect();
                v.sort_unstable();
                v.dedup();
                v
            };
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // Snapshot record words once while hashing, avoiding 2-3x re-reads
            // of title memory per slot when populating the dynamic table.
            let n_usize = n as usize;
            let mut stack_records = [[0u32; 3]; 64];
            let mut heap_records = Vec::new();
            let records: &mut [[u32; 3]] = if n_usize <= stack_records.len() {
                &mut stack_records[..n_usize]
            } else {
                heap_records.resize(n_usize, [0u32; 3]);
                &mut heap_records
            };
            let key = {
                let mut h = RecordHash::default();
                for (k, slot_words) in records.iter_mut().enumerate() {
                    let at = table + (k as u64) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    let words = unsafe { (at as *const [u32; 3]).read_unaligned() };
                    *slot_words = words;
                    h.add(words);
                }
                (table, n, h.0)
            };
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = (std::ptr::from_ref(plan) as usize, plan.direct.len(), stores, tested_depth);
            if let Some(known) = self.fresh_tables.get_mut(&key) {
                let first = known.first;
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again.
                let once = ready_once() && selected.is_empty() && !group.has_uav;
                if once
                    && known.epoch == list.epoch()
                    && let Some((_, depth)) = known.ready.iter().find(|(r, _)| *r == reader)
                {
                    if *depth {
                        *depth_read = true;
                    }
                    if let Some(title) = title_first {
                        for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                            let k = u.table_offset_dwords / 8;
                            if k < n && host.texture_slot_maybe_queued(title + k) {
                                host.texture_slot_tabled(title + k, true);
                            }
                        }
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                let mut entry_depth = false;
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if let Some(&words) = records.get(k)
                        && let Some(view) = crate::descriptor::view_from_words(words)
                    {
                        readable(list, u.kind, &view, stores, tested_depth, &mut entry_depth);
                        if let Some(title) = title_first
                            && host.texture_slot_maybe_queued(title + k as u32)
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k as u32, true);
                        }
                    }
                }
                for k in selected.drain(..) {
                    if group.entry(k).is_some() {
                        continue;
                    }
                    if let Some(&words) = records.get(k as usize)
                        && let Some(view) = crate::descriptor::view_from_words(words)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view, stores, tested_depth, &mut entry_depth);
                        if let Some(title) = title_first
                            && host.texture_slot_maybe_queued(title + k)
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, true);
                        }
                    }
                }
                *depth_read |= entry_depth;
                if once && let Some(known) = self.fresh_tables.get_mut(&key) {
                    // (The epoch as it is now: what this changed itself it
                    // need not do again.)
                    let epoch = list.epoch();
                    if known.epoch != epoch {
                        known.epoch = epoch;
                        known.ready.clear();
                    }
                    if known.ready.len() < 16 {
                        known.ready.push((reader, entry_depth));
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = self.alloc_dynamic(std::ptr::from_ref(heap) as usize, host, n) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new() });
            #[cfg(feature = "diagnostics")]
            note_table_made(key);
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                if n <= 64 {
                    host.slots_tabled_range(title, n);
                } else {
                    host.slots_tabled_indices(title, &group.by_descriptor, n);
                }
            }
            let list_views = crate::descriptor::host::list_views();
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            let mut stack_listed = [None; 64];
            let mut heap_listed = Vec::new();
            let listed_out: &mut [Option<crate::descriptor::host::Listed>] =
                if n_usize <= stack_listed.len() {
                    &mut stack_listed[..n_usize]
                } else {
                    heap_listed.resize(n_usize, None);
                    &mut heap_listed
                };
            let mut retired = Vec::new();
            if list_views {
                host.make_listed_batch(recording, first, records, listed_out, &mut retired);
            }
            let mut cbv_batch = CbvBatch::new(last_scratch_raw, last_scratch_base);
            let stats = table_stats();
            let (mut cbv_first, mut cbv_last, mut cbvs) = (u32::MAX, 0u32, 0u64);
            // Monotonic cursors into sorted `group.by_descriptor` and `selected`.
            let mut desc_cur = 0usize;
            let mut sel_cur = 0usize;
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                let words = records[k as usize];
                if stats && matches!(crate::descriptor::view_from_words(words), Some(View::Constant(..))) {
                    cbv_first = cbv_first.min(k);
                    cbv_last = k;
                    cbvs += 1;
                }
                while desc_cur < group.by_descriptor.len() && group.by_descriptor[desc_cur].0 < k {
                    desc_cur += 1;
                }
                let used = group
                    .by_descriptor
                    .get(desc_cur)
                    .filter(|&&(d, _)| d == k)
                    .map(|&(_, e)| &group.entries[e]);
                while sel_cur < selected.len() && selected[sel_cur] < k {
                    sel_cur += 1;
                }
                let is_selected = selected.get(sel_cur) == Some(&k);
                // A view this list has made before: its descriptor copied,
                // and nothing more if nothing changed in the list since.
                if let Some(mut listed) = listed_out[k as usize] {
                    let kind = used
                        .map(|u| u.kind)
                        .or_else(|| is_selected.then_some(listed.kind).flatten());
                    let was = (listed.ready, listed.tabled);
                    if let Some(kind) = kind {
                        if kind == ResourceType::Srv && listed.ready.0 == list.epoch() && listed.ready.1 == tested_depth {
                            if listed.ready.2 {
                                *depth_read = true;
                            }
                        } else if let Some(view) = crate::descriptor::host::listed_view(recording, words) {
                            let _ = crate::residency::take_staging_deferred();
                            let mut entry_depth = false;
                            readable(list, kind, &view, stores, tested_depth, &mut entry_depth);
                            *depth_read |= entry_depth;
                            if kind == ResourceType::Srv && !crate::residency::take_staging_deferred() {
                                listed.ready = (list.epoch(), tested_depth, entry_depth);
                            }
                        }
                    }
                    // (Told once per record and recording; with
                    // `PORTSIDE_TABLED_REREAD=1` also of a slot the queue
                    // holds again since: written after its first read.)
                    if let Some(title) = title_first
                        && listed.texture
                        && (listed.tabled != Some((title + k, kind.is_some()))
                            || (crate::descriptor::host::tabled_reread()
                                && kind.is_some()
                                && host.texture_slot_queued(title + k)))
                    {
                        listed.tabled = Some((title + k, kind.is_some()));
                        host.texture_slot_tabled(title + k, kind.is_some());
                        if kind.is_some() {
                            host.mirror_after(list, title + k, table + u64::from(k) * 32);
                        }
                    }
                    if was != (listed.ready, listed.tabled) {
                        crate::descriptor::host::note_listed(recording, words, listed);
                    }
                    continue;
                }
                match crate::descriptor::view_from_words(words) {
                    Some(View::Constant(address, size)) => {
                        let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
                            host.make_null_into(index, &mut retired);
                            continue;
                        };
                        let slot = (std::ptr::from_ref(heap) as usize, index);
                        list.defer_constants(to, address as *const u8, size as usize, slot);
                        cbv_batch.push(host, index, buffer, gpu, size, &mut retired);
                    }
                    Some(view) => {
                        host.make_at_into(index, &view, &mut retired);
                        let kind = used
                            .map(|u| u.kind)
                            .or_else(|| is_selected.then(|| view_kind(&view)).flatten());
                        if let Some(kind) = kind {
                            readable(list, kind, &view, stores, tested_depth, depth_read);
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                        }
                    }
                    None => {
                        host.make_null_into(index, &mut retired);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            cbv_batch.flush(host, &mut retired);
            if stats {
                TABLE_STATS[0].fetch_add(1, Ordering::Relaxed);
                TABLE_STATS[1].fetch_add(u64::from(n), Ordering::Relaxed);
                TABLE_STATS[2].fetch_add(cbvs, Ordering::Relaxed);
                if cbvs > 0 {
                    TABLE_STATS[3].fetch_add(1, Ordering::Relaxed);
                    TABLE_STATS[4].fetch_add(u64::from(cbv_last - cbv_first + 1), Ordering::Relaxed);
                    TABLE_STATS[5].fetch_add(u64::from(cbv_last + 1), Ordering::Relaxed);
                }
            }
            (last_scratch_raw, last_scratch_base) = cbv_batch.scratch_base();
            if !retired.is_empty() {
                crate::host::retire_resources(retired);
            }
            made.push((slot, first * 32));
        }
        made
    }

    /// The constant buffers of the table at `table`: its `span` slots from
    /// slot `k0` on, made afresh in dynamic slots (the constants copied when
    /// the list is submitted, as a table made afresh whole has them), once a
    /// list for the same records. The index of the first; `None` without
    /// room.
    #[allow(clippy::too_many_arguments)]
    fn cbvs_apart(
        &mut self,
        list: &HostList,
        heap: &'static crate::descriptor::Heap,
        host: &'static crate::descriptor::host::HostHeap,
        table: u64,
        k0: u32,
        span: u32,
        scratch: &mut (usize, u64),
    ) -> Option<u32> {
        let mut records = [[0u32; 3]; 64];
        let records = &mut records[..span as usize];
        let mut h = RecordHash::default();
        for (i, words) in records.iter_mut().enumerate() {
            let at = table + u64::from(k0 + i as u32) * 32;
            // SAFETY: a descriptor slot in title memory (the title's table
            // holds its constant buffers there).
            *words = unsafe { (at as *const [u32; 3]).read_unaligned() };
            h.add(*words);
        }
        // (Apart from whole tables of the same records: the high bit.)
        let key = (table + u64::from(k0) * 32, 0x8000_0000 | span, h.0);
        if let Some(known) = self.fresh_tables.get(&key) {
            return Some(known.first);
        }
        let first = self.alloc_dynamic(std::ptr::from_ref(heap) as usize, host, span)?;
        self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new() });
        if table_stats() {
            let cbvs = records
                .iter()
                .filter(|&&w| matches!(crate::descriptor::view_from_words(w), Some(View::Constant(..))))
                .count() as u64;
            TABLE_STATS[0].fetch_add(1, Ordering::Relaxed);
            TABLE_STATS[1].fetch_add(u64::from(span), Ordering::Relaxed);
            TABLE_STATS[7].fetch_add(u64::from(span), Ordering::Relaxed);
            TABLE_STATS[2].fetch_add(cbvs, Ordering::Relaxed);
            if cbvs > 0 {
                TABLE_STATS[3].fetch_add(1, Ordering::Relaxed);
                TABLE_STATS[4].fetch_add(u64::from(span), Ordering::Relaxed);
                TABLE_STATS[5].fetch_add(u64::from(span), Ordering::Relaxed);
            }
        }
        let mut retired = Vec::new();
        let mut cbv_batch = CbvBatch::new(scratch.0, scratch.1);
        for (i, &words) in records.iter().enumerate() {
            let index = first + i as u32;
            match crate::descriptor::view_from_words(words) {
                Some(View::Constant(address, size)) => {
                    let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
                        host.make_null_into(index, &mut retired);
                        continue;
                    };
                    let slot = (std::ptr::from_ref(heap) as usize, index);
                    list.defer_constants(to, address as *const u8, size as usize, slot);
                    cbv_batch.push(host, index, buffer, gpu, size, &mut retired);
                }
                // (Between two constant buffers; what the whole table
                // would have there.)
                Some(view) => host.make_at_into(index, &view, &mut retired),
                None => host.make_null_into(index, &mut retired),
            }
        }
        cbv_batch.flush(host, &mut retired);
        *scratch = cbv_batch.scratch_base();
        if !retired.is_empty() {
            crate::host::retire_resources(retired);
        }
        Some(first)
    }

    /// The word of `USER_TABLE_CBV` for the table of root parameter `slot`
    /// (`dword`: the slot of its first constant buffer in bits 0-15): the
    /// index of that buffer, made apart ([`Self::cbvs_apart`]) or where the
    /// table's base says.
    fn table_cbv_word(&self, compute: bool, made: &[(u8, u32)], slot: u8, dword: u32) -> u32 {
        if let Some(&(_, first)) = self.cbv_apart.iter().find(|c| c.0 == slot) {
            return first;
        }
        let base = match made.iter().find(|m| m.0 == slot) {
            Some(&(_, base)) => base,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        (base >> 5).wrapping_add(dword & 0xFFFF)
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = self.peek_pipeline() else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let p = self.resolve_pipeline();
        if crate::streamline::hudless_wanted()
            && let Some(p) = p
        {
            self.before_shown_target(list, p, vertices == 3 && instances == 1);
        }
        let Some(p) = p else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
            return;
        };
        let ready = self.prepare_for_pipeline(list, p, false, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !p.rects;
        let ran = ready && (!rects || self.rectangles(list, p, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            let frontend = if count == 3 && instances == 1 { self.native_frontend_viewport(p) } else { None };
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            list.before_gpu_work();
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            list.mark_gpu_cmd();
            let uav_sync = p.uav_write_sync();
            if uav_sync != 0 {
                list.mark_uav_dirty_stage(uav_sync);
                self.clamp_sync.note_stage_write(uav_sync);
            }
            if frontend.is_some() {
                viewports(list, &self.viewports);
            }
            self.drew(Some(p));
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// With frame generation (`crate::streamline`), before a draw into one
    /// colour target without depth: if the target is one the title presents,
    /// the draw is told there, where the colour without the interface is
    /// copied in front of the title's interface composite. `triangle`: one
    /// triangle, one instance (the composite's shape). Only copies and
    /// barriers are recorded; the target is moved back to a render target by
    /// the draw's own preparation.
    fn before_shown_target(&self, list: &HostList, p: &HostPipeline, triangle: bool) {
        if self.depth != 0 {
            return;
        }
        let &[target] = self.targets.as_slice() else {
            return;
        };
        if p.compute || p.mesh {
            return;
        }
        crate::streamline::before_target_draw(list, target as This, p, triangle);
    }

    /// With a patched Series X output below 4K (`PORTSIDE_NATIVE_1080P=1` or
    /// `PORTSIDE_NATIVE_1440P=1`, set by the runner when it patches the image):
    /// the frontend's last triangle is drawn in output pixels, but some screens
    /// project it against the legacy 3840x2160 canvas; for that draw the
    /// viewport is the canvas, so that the projection lands 1:1 on the patched
    /// target. The scissor and target stay at the patched output size. From
    /// DexNom's fork (`State::native_frontend_viewport`, GPL-3.0-or-later).
    fn native_frontend_viewport(&self, pipeline: &HostPipeline) -> Option<D3D12_VIEWPORT> {
        static TARGET: std::sync::OnceLock<Option<(f32, f32)>> = std::sync::OnceLock::new();
        let (target_w, target_h) = (*TARGET.get_or_init(|| {
            if std::env::var("PORTSIDE_NATIVE_1080P").as_deref() == Ok("1") {
                Some((1920.0, 1080.0))
            } else if std::env::var("PORTSIDE_NATIVE_1440P").as_deref() == Ok("1")
                || std::env::var("PORTSIDE_RENDER_1080P").as_deref() == Ok("1")
            {
                Some((2560.0, 1440.0))
            } else {
                None
            }
        }))?;
        if self.depth != 0 {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, target_w, target_h) {
            return None;
        }
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "0602c2384acbb3b2")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "a78d088fa55aa495")
        {
            return None;
        }
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix.as_chunks::<4>().0.iter().zip(legacy_projection).all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            tracing::info!(
                width = target_w as u32,
                height = target_h as u32,
                "the frontend's legacy 4K projection drawn on the patched target"
            );
        });
        Some(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, ..*viewport })
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&mut self, list: &HostList, p: &HostPipeline, count: u32, first: u32) -> bool {
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
            list.mark_d3d_cmd();
            // Scratch buffer overrides the title's VB on this slot.
            self.bound_vb[slot as usize] = None;
            self.vb_clean_mask &= !(1u32 << slot);
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        let p = self.resolve_pipeline();
        if crate::streamline::hudless_wanted()
            && let Some(p) = p
        {
            self.before_shown_target(list, p, false);
        }
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !p.is_some_and(|p| p.rects);
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && p.is_some_and(|p| self.prepare_for_pipeline(list, p, true, false));
        if ran {
            list.before_gpu_work();
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            list.mark_gpu_cmd();
            if let Some(p) = p
                && p.uav_write_sync() != 0
            {
                let uav_sync = p.uav_write_sync();
                list.mark_uav_dirty_stage(uav_sync);
                self.clamp_sync.note_stage_write(uav_sync);
            }
            self.drew(p);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self, from_dispatch: bool) {
        match &mut self.batch {
            Some(batch) if batches() == 2 || exact_batch_dirty() => {
                if from_dispatch {
                    batch.wrote_dispatch = true;
                } else {
                    batch.wrote_draw = true;
                }
            }
            batch => *batch = None,
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, p: Option<&HostPipeline>) {
        if p.is_none_or(HostPipeline::stores_buffer) {
            self.buffers_written(false);
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.copy_landed();
        self.clamp_sync.note_copy_write();
    }

    /// As [`State::copied`], for a copy at its place in the list
    /// (`HostList::place_copy`) that moved the list's write sequence from
    /// `before` to `after`: it waits for itself, so the next clamp does not
    /// wait for copies on its account ([`copies_synced`]; off: it does).
    pub(crate) fn copied_between(&mut self, before: u64, after: u64) {
        if !copies_synced() {
            self.copied();
            return;
        }
        self.copy_landed();
        self.clamp_sync.note_synced_copy(before, after);
    }

    fn copy_landed(&mut self) {
        self.window = None;
        if !exact_batch_dirty() {
            self.batch = None;
        }
        self.vb_clean_mask = 0;
        self.ib_clean = false;
        self.direct_table_cache.clear();
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        if !exact_batch_dirty()
            && self
                .batch
                .as_ref()
                .is_some_and(|b| b.wrote_dispatch || b.wrote_draw)
        {
            self.batch = None;
        }
        // Re-bind root descriptors/tables after barriers so Root Signature 1.1
        // `DATA_STATIC_WHILE_SET_AT_EXECUTE` on title read-only CBVs/SRVs is
        // 100% D3D12 spec-compliant even when a compute/copy pass mutates a
        // bound heap (e.g. the 174 MB constants+skinning heap) across a barrier.
        self.root_cache[0].invalidate();
        self.root_cache[1].invalidate();
        self.direct_table_cache.clear();
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let p = match self.resolve_pipeline_checked() {
            Err(()) => return false,
            Ok(Some(p)) => p,
            Ok(None) => {
                #[cfg(feature = "diagnostics")]
                crate::pipeline::note_drop(self.pipeline as This);
                return false;
            }
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.has_per_vertex_inputs();
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (PORTSIDE_MESH_TEST=skip)");
            return false;
        }

        // Step A: Eligibility & multi-arg metadata.
        use crate::indirect::merge;
        let compute = kind == DISPATCH;
        let single = max == 1 && count.is_none();
        let is_miss_ambient = compute
            && p.ambient_role() == Some(crate::ambient::Role::Miss)
            && crate::ambient::on_for(crate::ambient::Role::Miss);
        let alone = p.is_builder()
            || (kind == MESH && mesh_test() == 2)
            || (!compute && self.is_bake_draw(p))
            || is_miss_ambient;
        let uses_ia = matches!(kind, DRAW | INDEXED);
        let multi_plan = p.multi_plan.as_ref().filter(|plan| plan.stride(kind).is_some());
        let joining = merge::on();
        let multi_joining = merge::multi_on();
        let want_multi_slot = multi_joining && multi_plan.is_some();
        let (slot_stride, slot_payload_dwords) = match (want_multi_slot, multi_plan) {
            (true, Some(plan)) => (plan.stride(kind).unwrap(), plan.payload_dwords),
            _ => (crate::indirect::batch::SLOT, 0),
        };
        let mut tabled_views = merge::TabledViews::default();
        if let Some(plan) = multi_plan {
            let roots = self.roots_ref(compute);
            for &slot in &plan.tabled_views {
                let addr = match roots.get(usize::from(slot)) {
                    Some(&Root::View(a)) => a,
                    _ => 0,
                };
                tabled_views.push(addr);
            }
        }

        // Step B: Ensure batch BEFORE `bind()`, deferring job placement until
        // bind/join succeeds so failed binds waste no batch slots.
        let id = args.id();
        let offset = args.offset(arguments);
        let mut using_batch = false;
        let mut batch_scratch: Option<ID3D12Resource> = None;
        let mut clamped = false;
        let mut non_batch: Option<(ID3D12Resource, u64, u32)> = None;

        if batches() > 0 && single {
            const BATCH_USE: usize = usize::MAX - 0x78;
            if list.first_use(BATCH_USE) {
                self.batch = None;
            }
            if exact_batch_dirty() {
                if let Some(b) = &self.batch {
                    let from = offset as usize;
                    let to = offset.saturating_add(len) as usize;
                    if list.shadow_range_written_since(id as usize, from, to, b.opened_at_seq) {
                        // This exact indirect argument range was modified on GPU after the
                        // batch's clamp pass ran; close the batch and open a fresh one.
                        self.batch = None;
                    }
                }
            } else if kind != DISPATCH && self.batch.as_ref().is_some_and(|b| b.wrote_dispatch) {
                // Legacy fallback (`PORTSIDE_INDIRECT_BATCH_EXACT=0`): a draw after
                // dispatches waits for them; consecutive `stores` draws stay in the batch.
                self.batch = None;
            }
            args.refresh(list, arguments, len);
            let fits = self.batch.as_ref().is_some_and(|b| {
                if want_multi_slot {
                    b.table
                        .can_place_multi(id, offset, kind, slot_stride, slot_payload_dwords)
                } else {
                    b.table.can_place(id, offset, kind)
                }
            });
            if fits {
                if self.recent_arg_copies.front_id() != Some(id) {
                    self.recent_arg_copies
                        .record(id, std::sync::Arc::downgrade(&args));
                }
                batch_scratch = self.batch.as_ref().map(|b| b.scratch.clone());
                using_batch = true;
                self.window = None;
            } else {
                self.batch = None;
                // What is held back runs before the new batch's pass.
                unsettle_indirect(list);
                let opened_at_seq = list.shadow_write_seq();
                let pre_sync = self.clamp_sync.next_pre_sync(list);
                let recent = self.recent_arg_copies.merged_with_global(&args);
                if let Some((table, scratch)) = crate::indirect::open_batch_with(
                    list,
                    (id, &args.buffer),
                    &recent,
                    pre_sync,
                    true,
                ) {
                    list.mark_gpu_cmd();
                    self.clamp_sync.mark_clamped(list);
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                    self.root_cache[1].invalidate();
                    let can = if want_multi_slot {
                        table.can_place_multi(id, offset, kind, slot_stride, slot_payload_dwords)
                    } else {
                        table.can_place(id, offset, kind)
                    };
                    if can {
                        batch_scratch = Some(scratch.clone());
                        self.batch = Some(Batch {
                            table,
                            scratch,
                            opened_at_seq,
                            wrote_dispatch: false,
                            wrote_draw: false,
                        });
                        using_batch = true;
                        clamped = true;
                        self.window = None;
                    }
                }
            }
        }

        if !using_batch {
            // A window of records clamped in one pass (`windows`), or a
            // single-execution clamp (`bound`).
            const WINDOW_USE: usize = usize::MAX - 0x77;
            let windowed = windows()
                && kind != DISPATCH
                && single
                && !p.stores_buffer();
            if !windowed || list.first_use(WINDOW_USE) {
                self.window = None;
            }
            let same = |w: &Window| w.copy == id && w.kind == kind && w.stride == stride;
            let hit = self
                .window
                .as_ref()
                .filter(|w| same(w) && offset >= w.base)
                .filter(|w| {
                    (offset - w.base) % u64::from(w.step) == 0
                        && (offset - w.base) / u64::from(w.step) < u64::from(w.records)
                })
                .map(|w| (w.scratch.clone(), offset - w.base, w.step));
            if let Some(h) = hit {
                non_batch = Some(h);
                clamped = false;
            } else {
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (
                                step as u32,
                                (if w.records == 1 { 16 } else { w.records * 2 })
                                    .min(fit)
                                    .max(1),
                            )
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                unsettle_indirect(list);
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                let pre_sync = self.clamp_sync.next_pre_sync(list);
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead_with(
                        list,
                        (&args.buffer, offset),
                        (kind, step, records),
                        pre_sync,
                        true,
                    )
                } else {
                    crate::indirect::bound_with(
                        list,
                        (&args.buffer, offset),
                        count_arg,
                        (kind, step, records),
                        pre_sync,
                        true,
                    )
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                if records > 0 {
                    list.mark_gpu_cmd();
                } else {
                    list.mark_d3d_cmd();
                }
                self.clamp_sync.mark_clamped(list);
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.root_cache[1].invalidate();
                self.window = windowed.then(|| Window {
                    copy: id,
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                non_batch = Some((bounded, 0, step));
                clamped = true;
            }
        }

        // Step C: Candidate join check (lock-free around `prepare_multi_payload`!).
        // Wave 9 note (`DispatchBuckets`): bucketing interleaved barrier-free
        // compute indirects (`A_0, B_0, A_1` -> `[A_0, A_1]`, `[B_0]`) requires
        // coordinated edits in `host.rs` (flushing active buckets from
        // `HostList::flush_indirect` on `title_call`/`note_gpu_barrier`/`close`
        // with per-bucket PSO+root rebind) plus deferred per-bucket `place_multi`
        // (or per-bucket scratch arenas in `indirect/batch.rs`) so interleaved
        // buckets do not collide on `batch::Table::dst_used`.
        let (prev_run, has_held) = {
            let run = list.indirect_run();
            (
                run.as_ref().map(|(r, _)| *r),
                run.as_ref().is_some_and(|(_, h)| h.is_some()),
            )
        };
        let mut joined = false;
        let mut joined_multi = false;
        let mut verdict_override: Option<merge::Verdict> = None;
        let pso_raw = p.pso_raw();

        if !clamped
            && has_held
            && let Some(prev) = prev_run
        {
            if using_batch {
                let scratch_raw = batch_scratch.as_ref().unwrap().as_raw() as usize;
                let tentative_at = if want_multi_slot {
                    self.batch.as_ref().map(|b| b.table.next_dst_offset())
                } else {
                    self.batch
                        .as_ref()
                        .and_then(|b| b.table.preview_plain_offset(id, offset, kind))
                };
                if let Some(at) = tentative_at {
                    let tentative_call = merge::Call {
                        calls: list.title_calls(),
                        rebinds: self.rebinds(),
                        kind,
                        pipeline: pso_raw,
                        single,
                        alone,
                        clamped: false,
                        uses_ia,
                        multi_capable: multi_plan.is_some(),
                        tabled_views,
                        epoch: list.gpu_epoch(),
                        buffer: scratch_raw,
                        at,
                        step: slot_stride,
                        payload_bytes: slot_payload_dwords * 4,
                    };
                    match merge::verdict(Some(&prev), &tentative_call) {
                        merge::Verdict::Joins if joining => {
                            let payload = prev.last_payload;
                            let placed = self.batch.as_mut().and_then(|b| {
                                if want_multi_slot {
                                    b.table.place_multi(
                                        id,
                                        offset,
                                        kind,
                                        slot_stride,
                                        payload.as_slice(),
                                    )
                                } else {
                                    b.table.place(id, offset, kind)
                                }
                            });
                            if let Some(placed_at) = placed {
                                let mut run = list.indirect_run();
                                if let Some((r, Some(held))) = run.as_mut()
                                    && placed_at == r.next()
                                {
                                    if held.strided_sig.is_none() {
                                        held.strided_sig = host_signature(kind, r.step);
                                    }
                                    if held.strided_sig.is_some() {
                                        r.join(&tentative_call, list.gpu_epoch(), false, payload);
                                        joined = true;
                                    }
                                }
                            }
                        }
                        merge::Verdict::JoinsMulti if multi_joining => {
                            if let Some(plan) = multi_plan {
                                match self.prepare_multi_payload(list, p, plan, compute) {
                                    Err(()) => {
                                        why("prepare_multi_payload dynamic table OOM");
                                        return false;
                                    }
                                    Ok(Some(payload)) if list.is_holding() => {
                                        if let Some(multi_sig) = p.multi_signature_ref(kind)
                                            && let Some(placed_at) =
                                                self.batch.as_mut().and_then(|b| {
                                                    b.table.place_multi(
                                                        id,
                                                        offset,
                                                        kind,
                                                        slot_stride,
                                                        payload.as_slice(),
                                                    )
                                                })
                                        {
                                            let mut run = list.indirect_run();
                                            if let Some((r, Some(held))) = run.as_mut()
                                                && placed_at == r.next()
                                            {
                                                if held.multi_sig.is_none() {
                                                    held.multi_sig = Some(multi_sig.clone());
                                                }
                                                r.join(
                                                    &tentative_call,
                                                    list.gpu_epoch(),
                                                    true,
                                                    payload,
                                                );
                                                // D3D12 resets root state after multi-arg ExecuteIndirect;
                                                // invalidate now so the next non-joined bind rebinds all roots.
                                                self.root_cache[usize::from(compute)].invalidate();
                                                joined = true;
                                                joined_multi = true;
                                            }
                                        }
                                        if !joined {
                                            verdict_override =
                                                Some(merge::Verdict::ReboundNotMulti);
                                        }
                                    }
                                    Ok(_) => {
                                        // Either an in-list barrier/copy fired inside `tables()`
                                        // (flushing 0..k-1 and clearing `is_holding`), or a CBV/view
                                        // was unset/unaligned.
                                        verdict_override = Some(if !list.is_holding() {
                                            merge::Verdict::Unsettled
                                        } else {
                                            merge::Verdict::ReboundNotMulti
                                        });
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            } else if let Some((ref bounded, at, step)) = non_batch {
                let tentative_call = merge::Call {
                    calls: list.title_calls(),
                    rebinds: self.rebinds(),
                    kind,
                    pipeline: pso_raw,
                    single,
                    alone,
                    clamped: false,
                    uses_ia,
                    multi_capable: false,
                    tabled_views,
                    epoch: list.gpu_epoch(),
                    buffer: bounded.as_raw() as usize,
                    at,
                    step,
                    payload_bytes: 0,
                };
                if joining && merge::verdict(Some(&prev), &tentative_call) == merge::Verdict::Joins
                {
                    let mut run = list.indirect_run();
                    if let Some((r, Some(held))) = run.as_mut()
                        && at == r.next()
                    {
                        if held.strided_sig.is_none() {
                            held.strided_sig = host_signature(kind, r.step);
                        }
                        if held.strided_sig.is_some() {
                            r.join(
                                &tentative_call,
                                list.gpu_epoch(),
                                false,
                                merge::MultiPayload::default(),
                            );
                            joined = true;
                        }
                    }
                }
            }
        }

        if joined {
            merge::count(
                if joined_multi {
                    merge::Verdict::JoinsMulti
                } else {
                    merge::Verdict::Joins
                },
                true,
                joined_multi,
            );
        } else {
            // Step D: Non-joined path — flush any held run before binding Call 0.
            {
                let mut run = list.indirect_run();
                let had_held = run.as_ref().is_some_and(|(_, h)| h.is_some());
                if run
                    .as_ref()
                    .is_some_and(|(r, h)| h.is_some() && r.records > 1 && r.varying_roots)
                {
                    self.root_cache[usize::from(compute)].invalidate();
                }
                list.record_held(&mut run);
                if had_held {
                    list.mark_gpu_cmd();
                }
                if let Some((r, _)) = run.as_mut() {
                    r.settled = false;
                }
            }
            let gpu_epoch_before = list.gpu_epoch();
            let mut captured_payload: Option<merge::MultiPayload> = None;
            let want_capture = want_multi_slot && using_batch;
            let ran = match kind {
                DRAW | INDEXED => self.prepare_for_pipeline_payload(
                    list,
                    p,
                    kind == INDEXED,
                    false,
                    want_capture.then_some(&mut captured_payload),
                ),
                MESH => self.prepare_for_pipeline_payload(
                    list,
                    p,
                    false,
                    true,
                    want_capture.then_some(&mut captured_payload),
                ),
                DISPATCH => self.bind_inner(
                    list,
                    p,
                    true,
                    want_capture.then_some(&mut captured_payload),
                ),
                _ => false,
            };
            if !ran {
                #[cfg(feature = "diagnostics")]
                why(&format!("prepare failed: {}", take_failed()));
                return false;
            }
            // Flush all transitions / barriers queued during bind/prepare in one
            // batch BEFORE holding Call 0 or executing immediately.
            list.before_gpu_work();

            let (bounded, at, step, payload_bytes, call_multi_capable, call_payload) =
                if using_batch {
                    let Some(b) = self.batch.as_mut() else {
                        why("batch cleared during bind");
                        return false;
                    };
                    let scratch = b.scratch.clone();
                    if want_capture
                        && let Some(payload) = captured_payload
                        && let Some(placed_at) = b.table.place_multi(
                            id,
                            offset,
                            kind,
                            slot_stride,
                            payload.as_slice(),
                        )
                    {
                        (
                            scratch,
                            placed_at,
                            slot_stride,
                            slot_payload_dwords * 4,
                            true,
                            payload,
                        )
                    } else if let Some(placed_at) = b.table.place(id, offset, kind) {
                        (
                            scratch,
                            placed_at,
                            crate::indirect::batch::SLOT,
                            0,
                            multi_plan.is_some() && !multi_joining,
                            merge::MultiPayload::default(),
                        )
                    } else if let Some(min) = crate::indirect::min_stride(kind)
                        && let Some(placed_at) = b.table.place_multi(id, offset, kind, min, &[])
                    {
                        (
                            scratch,
                            placed_at,
                            min,
                            0,
                            false,
                            merge::MultiPayload::default(),
                        )
                    } else {
                        why("batch full after bind");
                        return false;
                    }
                } else {
                    let Some((bounded, at, step)) = non_batch else {
                        why("no indirect scratch buffer");
                        return false;
                    };
                    (bounded, at, step, 0, false, merge::MultiPayload::default())
                };

            let call = merge::Call {
                calls: list.title_calls(),
                rebinds: self.rebinds(),
                kind,
                pipeline: pso_raw,
                single,
                alone,
                clamped,
                uses_ia,
                multi_capable: call_multi_capable,
                tabled_views,
                epoch: gpu_epoch_before,
                buffer: bounded.as_raw() as usize,
                at,
                step,
                payload_bytes,
            };
            let verdict = verdict_override
                .unwrap_or_else(|| merge::verdict(prev_run.as_ref(), &call));
            merge::count(verdict, false, false);

            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                self.op_text(
                    format!("indirect kind {kind} max {max} at {arguments:#x}"),
                    compute,
                )
            });
            #[cfg(feature = "diagnostics")]
            list.ran_indirect(pso_raw, &p.name, kind, max, &self.user);

            let gpu_epoch_after = list.gpu_epoch();
            if joining && call.single && !call.alone {
                // Held back for the next ones to join.
                *list.indirect_run() = Some((
                    merge::Run::of(&call, gpu_epoch_after, call_payload),
                    Some(merge::Held {
                        single_sig: signature.clone(),
                        strided_sig: None,
                        multi_sig: None,
                        buffer: bounded.clone(),
                    }),
                ));
                list.hold_indirect();
                list.mark_gpu_cmd();
            } else {
                if kind == MESH {
                    self.mesh_scissor(list, true);
                }
                // SAFETY: an open list with everything set; the scratch buffer and
                // host copies are kept alive by the list, and the signature is cached.
                unsafe {
                    list.list.ExecuteIndirect(
                        &signature,
                        max,
                        &bounded,
                        at + u64::from(payload_bytes),
                        counter.as_ref().map(|(s, _)| &s.buffer),
                        counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
                    )
                };
                list.mark_gpu_cmd();
                if kind == MESH {
                    self.mesh_scissor(list, false);
                }
                let mut run = list.indirect_run();
                match run.as_mut() {
                    Some((r, _)) if verdict == merge::Verdict::Joins => {
                        r.join(&call, gpu_epoch_after, false, call_payload)
                    }
                    _ => *run = Some((merge::Run::of(&call, gpu_epoch_after, call_payload), None)),
                }
            }
        }

        let uav_sync = p.uav_write_sync();
        if uav_sync != 0 {
            list.mark_uav_dirty_stage(uav_sync);
            self.clamp_sync.note_stage_write(uav_sync);
        }
        if compute {
            self.buffers_written(true);
        } else {
            self.drew(Some(p));
        }
        // The stand-in for reflections after the program that gives rays
        // that found nothing the sky (`crate::ambient`, `Role::Miss`): the
        // execution held back is recorded first. (Not after one joined to
        // the run before: the tables noted are another program's.)
        if compute
            && !joined
            && let Some(role @ crate::ambient::Role::Miss) = p.ambient_role()
            && crate::ambient::on_for(role)
        {
            unsettle_indirect(list);
            if self.ambient(list, p, role) {
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.root_cache[1].invalidate();
                let cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
                list.mark_uav_dirty_stage(cs);
                self.clamp_sync.note_stage_write(cs);
            }
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if compute {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// Before something is recorded into `list` for an indirect execution (a
/// clamp pass, a binding): the execution held back is recorded first, and
/// the list's run is no longer one the next execution can join without
/// binding again ([`crate::indirect::merge`]).
fn unsettle_indirect(list: &HostList) {
    list.flush_indirect();
    if let Some((run, _)) = list.indirect_run().as_mut() {
        run.settled = false;
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/Portside bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `PORTSIDE_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    thread_local! {
        static LOCAL: std::cell::RefCell<Vec<((u32, u32), ID3D12CommandSignature)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    if let Some(s) = LOCAL.with(|local| {
        local
            .borrow()
            .iter()
            .find(|(k, _)| *k == (kind, stride))
            .map(|(_, s)| s.clone())
    }) {
        return Some(s);
    }
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let signature = if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        s.clone()
    } else {
        let argument = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
            ..Default::default()
        };
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: stride,
            NumArgumentDescs: 1,
            pArgumentDescs: &argument,
            NodeMask: 0,
        };
        let mut signature: Option<ID3D12CommandSignature> = None;
        // SAFETY: a description of one argument; no root arguments.
        let result = unsafe {
            crate::host::host()?.device.CreateCommandSignature(
                &desc,
                None::<&ID3D12RootSignature>,
                &mut signature,
            )
        };
        if let Err(e) = result {
            once!(error = %e, kind, stride, "host command signature refused");
            return None;
        }
        let signature = signature?;
        made.push(((kind, stride), signature.clone()));
        signature
    };
    drop(made);
    LOCAL.with(|local| {
        local.borrow_mut().push(((kind, stride), signature.clone()));
    });
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    ready: Vec<((usize, usize, bool, usize), bool)>,
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`PORTSIDE_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("PORTSIDE_READY_ONCE")
}

/// Whether a table's constant buffers are made apart in dynamic slots, its
/// other views read in the title's own slots, for a shader that reads them
/// at the index the host gives (`USER_TABLE_CBV`); `PORTSIDE_CBV_APART=0`:
/// such tables made afresh whole, as before 5 Dec. (A frame made about 410
/// thousand slots afresh for whole tables, 80 thousand of them constant
/// buffers; the dynamic slots, 262 thousand, ran out after camera cuts and
/// draws whose table found none were dropped: the trees' missing leaves.)
fn cbv_apart_on() -> bool {
    crate::toggled!("PORTSIDE_CBV_APART")
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

/// Stack-buffered CBV batch flushed via [`HostHeap::constant_batch_into`] so
/// each dynamic descriptor table coalesces its CBV + raw-twin copies into one
/// `CopyDescriptors` call per kind and avoids per-slot `GetGPUVirtualAddress`.
const MAX_CBV_BATCH: usize = 16;

struct CbvBatch {
    bufs: [std::mem::MaybeUninit<ID3D12Resource>; MAX_CBV_BATCH],
    meta: [std::mem::MaybeUninit<(u32, u64, u64, u32)>; MAX_CBV_BATCH],
    len: usize,
    last_raw: usize,
    last_base_gpu: u64,
}

impl Drop for CbvBatch {
    fn drop(&mut self) {
        let len = self.len;
        self.len = 0;
        for slot in &mut self.bufs[..len] {
            // SAFETY: `self.bufs[..len]` holds initialized `ID3D12Resource` values.
            unsafe { slot.assume_init_drop() };
        }
    }
}

impl CbvBatch {
    #[inline]
    fn new(last_raw: usize, last_base_gpu: u64) -> Self {
        Self {
            bufs: [const { std::mem::MaybeUninit::uninit() }; MAX_CBV_BATCH],
            meta: [std::mem::MaybeUninit::uninit(); MAX_CBV_BATCH],
            len: 0,
            last_raw,
            last_base_gpu,
        }
    }

    #[inline]
    fn scratch_base(&self) -> (usize, u64) {
        (self.last_raw, self.last_base_gpu)
    }

    #[inline]
    fn push(
        &mut self,
        host: &crate::descriptor::host::HostHeap,
        index: u32,
        buffer: ID3D12Resource,
        gpu: u64,
        size: u32,
        retired: &mut Vec<ID3D12Resource>,
    ) {
        if self.len == MAX_CBV_BATCH {
            self.flush(host, retired);
        }
        let raw = buffer.as_raw() as usize;
        let base_gpu = if raw == self.last_raw {
            self.last_base_gpu
        } else {
            // SAFETY: `buffer` is a live D3D12 buffer owned by `list`'s scratch/upload
            // chunks for the duration of this open command list.
            let base = unsafe { buffer.GetGPUVirtualAddress() };
            self.last_raw = raw;
            self.last_base_gpu = base;
            base
        };
        let i = self.len;
        self.bufs[i].write(buffer);
        self.meta[i].write((index, base_gpu, gpu, size));
        self.len = i + 1;
    }

    #[inline]
    fn flush(
        &mut self,
        host: &crate::descriptor::host::HostHeap,
        retired: &mut Vec<ID3D12Resource>,
    ) {
        let len = self.len;
        if len == 0 {
            return;
        }
        {
            let mut items: [std::mem::MaybeUninit<(u32, &ID3D12Resource, u64, u64, u32)>;
                MAX_CBV_BATCH] = [std::mem::MaybeUninit::uninit(); MAX_CBV_BATCH];
            for ((dst, meta), buf) in items[..len]
                .iter_mut()
                .zip(&self.meta[..len])
                .zip(&self.bufs[..len])
            {
                // SAFETY: `self.meta[..len]` and `self.bufs[..len]` were initialized in `push`.
                let (index, base_gpu, gpu, size) = unsafe { meta.assume_init() };
                // SAFETY: as above; reference lives until `constant_batch_into` returns.
                let buf_ref = unsafe { buf.assume_init_ref() };
                dst.write((index, buf_ref, base_gpu, gpu, size));
            }
            // SAFETY: `items[..len]` was initialized above and `MaybeUninit<T>` has `T`'s layout.
            let slice: &[(u32, &ID3D12Resource, u64, u64, u32)] =
                unsafe { std::slice::from_raw_parts(items.as_ptr().cast(), len) };
            host.constant_batch_into(slice, retired);
        }
        self.len = 0;
        for slot in &mut self.bufs[..len] {
            // SAFETY: `self.bufs[..len]` held initialized `ID3D12Resource` values and
            // `self.len` is already 0 so `Drop` will never double-drop them.
            unsafe { slot.assume_init_drop() };
        }
    }
}

/// Computes the legal D3D12 SRV resource state and whether the bound read-only
/// depth target was matched. On compute command lists (`is_compute == true`),
/// strictly requests `NON_PIXEL_SHADER_RESOURCE` (`0x40`) so illegal
/// `PIXEL_SHADER_RESOURCE` (`0x80`) and `DEPTH_READ` (`0x20`) bits are never emitted.
#[inline]
fn readable_srv_state(is_compute: bool, tested_depth: usize, matches_depth: bool) -> (u32, bool) {
    if is_compute {
        (NON_PIXEL_SHADER_RESOURCE, false)
    } else if tested_depth != 0 && matches_depth {
        (DEPTH_READ | SHADER_RESOURCE, true)
    } else {
        (SHADER_RESOURCE, false)
    }
}

/// Convenience wrapper for non-draw SRV uploads (bake/heap texture passes).
#[inline]
fn readable_srv(list: &HostList, view: &View) {
    let mut ignored = false;
    readable(list, ResourceType::Srv, view, true, 0, &mut ignored);
}

fn readable(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    stores: bool,
    tested_depth: usize,
    depth_read: &mut bool,
) {
    readable_with_summary(list, kind, view, stores, tested_depth, depth_read, None);
}

fn readable_with_summary(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    stores: bool,
    tested_depth: usize,
    depth_read: &mut bool,
    mut summary: Option<&mut DirectGroupSummary>,
) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if stores || !write_skip() {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(address, len, 0);
                let clamped = len.min(shadow.left(address));
                shadow.gpu_writes(list, address, len);
                if clamped > 0
                    && let Some(s) = summary.as_deref_mut()
                {
                    s.uav_buf_writes.push((address, clamped));
                }
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, desc), ResourceType::Srv) => {
            let is_compute = list.is_compute();
            // Zero-copy castable alias: the SRV already binds directly on the
            // compute-written source resource via relaxed format casting, so
            // skip `texture::alias` and transition the source directly.
            if let Some((source, _)) = crate::resource::castable_alias_source(*resource as This) {
                let matches = tested_depth == *resource || tested_depth == source.get() as usize;
                let (state, hit_depth) = readable_srv_state(is_compute, tested_depth, matches);
                if hit_depth {
                    *depth_read = true;
                    if let Some(s) = summary.as_deref_mut() {
                        s.depth_read = true;
                    }
                }
                crate::list::ensure_state(list, source.get(), state);
                return;
            }
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source.get()));
            if aliased
                && let Some(s) = summary.as_deref_mut()
            {
                // Aliased texture copies check `write_gen` of their source
                // texture on every draw; keep uncached so updates are never missed.
                s.cacheable = false;
            }
            if !aliased
                && let Some(t) = crate::resource::host_copy(*resource as This)
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, desc) {
                    (Some(_), Some(d)) => crate::resource::first_mip(d),
                    _ => 0,
                };
                if summary.is_some() {
                    let _ = crate::residency::take_staging_deferred();
                }
                crate::texture::upload_from(list, *resource as This, first);
                if let Some(s) = summary.as_deref_mut()
                    && crate::residency::take_staging_deferred()
                {
                    s.cacheable = false;
                }
            }
            // A depth texture shaders also write: what they wrote, first.
            let _ = list.twin_use_sub(
                *resource as This,
                false,
                false,
                crate::resource::srv_twin_subresources(*desc),
            );
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (state, hit_depth) =
                readable_srv_state(is_compute, tested_depth, tested_depth == *resource);
            if hit_depth {
                *depth_read = true;
                if let Some(s) = summary.as_deref_mut() {
                    s.depth_read = true;
                }
            }
            crate::list::ensure_state(list, *resource as This, state);
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, desc), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use_sub(
                *resource as This,
                true,
                true,
                crate::resource::uav_twin_subresources(*desc),
            ) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
                if let Some(s) = summary.as_deref_mut() {
                    s.uav_tex_writes.push(*resource);
                }
            } else if let Some(s) = summary.as_deref_mut() {
                // Depth/colour twin UAV writes rely on `list.twins_written()`
                // after bind; keep them uncached so twin state is never skipped.
                s.cacheable = false;
            }
            crate::resource::note_written(*resource as This);
        }
        _ => {}
    }
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `PORTSIDE_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("PORTSIDE_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
    list.mark_d3d_cmd();
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
    list.mark_d3d_cmd();
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
    list.mark_d3d_cmd();
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
    list.mark_d3d_cmd();
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
        list.mark_d3d_cmd();
    }
}

/// `PORTSIDE_BUILDER_LOG=<frame>`: from that frame on, the structure builder's
/// dispatches (pipeline, threads in a group, root views, those written, root
/// constants, and the first two dwords title memory has at each view outside
/// buffers), 60,000 of them at most.
#[cfg(feature = "diagnostics")]
fn log_builder_dispatch(name: &str, list: usize, addresses: &[u64], written: &[u64], constants: &[u32], threads: Option<[u32; 3]>) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static FROM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    static SAID: AtomicU32 = AtomicU32::new(0);
    let Some(from) = *FROM.get_or_init(|| std::env::var("PORTSIDE_BUILDER_LOG").ok().and_then(|v| v.trim().parse().ok())) else {
        return;
    };
    let frame = crate::frame::current();
    if frame < from || SAID.fetch_add(1, Ordering::Relaxed) >= 60_000 {
        return;
    }
    let mut heads = String::new();
    for &at in addresses {
        if at < 1 << 32 || at & 7 != 0 || crate::shadow::in_buffer(at, 1).is_some() || !crate::texture::committed(at as *const u8, 8) {
            continue;
        }
        let mut b = [0u8; 8];
        crate::host::copy_mapped(b.as_mut_ptr(), at as *const u8, 8, false);
        heads += &format!(" {at:#x}={:016x}", u64::from_le_bytes(b));
    }
    tracing::info!(
        "builder dispatch: frame {frame} list {list:x} {name} threads {threads:?} views {addresses:x?} written {written:x?} constants {:x?} heads{heads}",
        &constants[..constants.len().min(12)]
    );
}

/// Before a dispatch of the structure builder: how often the list still had
/// shader writes no barrier waited for (diag: said every 4,096th builder
/// dispatch), and with `PORTSIDE_BUILDER_BARRIER=1` a barrier for them, so that
/// no step of the builder runs beside the one before it.
fn builder_sync(list: &crate::host::HostList) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("PORTSIDE_BUILDER_BARRIER").is_some_and(|v| v == "1"));
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static ALL: AtomicU64 = AtomicU64::new(0);
        static DIRTY: AtomicU64 = AtomicU64::new(0);
        let dirty = list.uav_dirty();
        let n = ALL.fetch_add(1, Relaxed) + 1;
        let d = DIRTY.fetch_add(u64::from(dirty), Relaxed) + u64::from(dirty);
        if n.is_multiple_of(4096) {
            tracing::info!(n, after_unwaited_writes = d, barrier = on, "builder dispatches");
        }
    }
    if on {
        list.request_sync_uav_barrier();
    }
}

/// The frame [`PASS_FRAME_NANOS`] counts for, and the nanoseconds its runs
/// of the pass over textures picked by index took ([`texspk_pass_ms`]).
static PASS_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static PASS_FRAME_NANOS: AtomicU64 = AtomicU64::new(0);

/// The milliseconds a frame's runs of the pass over textures picked by index
/// take together at most (`PORTSIDE_TEXSPK_PASS_MS=<n>`, 1 to 1000; unset or
/// 0: each run within `PORTSIDE_TEXTURE_STAGE_MS` alone, as before). The
/// slots left wait for the next frame's runs, as those past a run's time do
/// now; runs before a bake keep their own budget.
///
/// The pass runs several times a frame (its own, the early one at the
/// frame's first draw, 16 ms each in the launcher): walking through the
/// world it took 2.2-2.7 s of each 5 seconds in the stretches with frames
/// over 50 ms (3,000 uploads a second, every one through a staging buffer
/// made for it and detiled whole), 0.6-0.9 s in calm ones. With 8 ms (RTX
/// 4090, Ryzen 9 7950X3D, DLSS Quality, no frame cap, the walking route
/// through the first boat mission) the mean went from 39.4 to 47.0 fps.
/// What changes for the picture: a texture picked by index may show a frame
/// or more later in such a burst (its slot shows what it showed until then,
/// `PORTSIDE_SHOW_NEW_LATER`).
fn texspk_pass_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("PORTSIDE_TEXSPK_PASS_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(|ms| ms.min(1000))
    })
}

/// A run's time within the frame's cap of `cap_ms` milliseconds when the
/// frame's runs took `spent_ns` nanoseconds already: no more than `span`.
fn pass_span_left(span: std::time::Duration, cap_ms: u64, spent_ns: u64) -> std::time::Duration {
    let cap = std::time::Duration::from_millis(cap_ms);
    span.min(cap.saturating_sub(std::time::Duration::from_nanos(spent_ns)))
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod tests {
    use super::staging_budget_per_frame;

    #[test]
    fn a_frames_pass_runs_share_the_texspk_cap() {
        use super::pass_span_left;
        use std::time::Duration;
        let ms = Duration::from_millis;
        // The first run of a frame: the run's own time, or the cap if less.
        assert_eq!(pass_span_left(ms(16), 8, 0), ms(8));
        assert_eq!(pass_span_left(ms(4), 8, 0), ms(4));
        // Later runs: what the frame has left.
        assert_eq!(pass_span_left(ms(16), 8, 5_000_000), ms(3));
        // Spent: nothing (the run stops at its first slot).
        assert_eq!(pass_span_left(ms(16), 8, 9_000_000), Duration::ZERO);
    }

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }

    /// The bake's decoration records: the range at byte 0x78 of its
    /// constants, only a plausible one.
    #[test]
    fn a_bakes_record_range_is_read_at_0x78() {
        use super::bake_record_range;
        let mut constants = vec![0u32; 0x80 / 4];
        assert_eq!(bake_record_range(&constants), None);
        constants[0x78 / 4] = 3;
        constants[0x7c / 4] = 7;
        assert_eq!(bake_record_range(&constants), Some((3, 7)));
        // Empty, reversed, implausibly long, or not there.
        constants[0x7c / 4] = 3;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 2;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 257;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 256;
        assert_eq!(bake_record_range(&constants), Some((3, 259)));
        assert_eq!(bake_record_range(&constants[..0x78 / 4 + 1]), None);
    }

    /// Slot numbers among a bake's words: each once in the order they come,
    /// not 0, only those that hold a texture view, at most 1,024.
    #[test]
    fn bake_candidates_are_texture_slots_once() {
        use super::bake_candidates;
        let words = vec![12, 0, 9, 12, 0x3f80_0000, 5, 9, 7];
        assert_eq!(bake_candidates(words, |w| w < 1000 && w != 7), vec![12, 9, 5]);
        let many: Vec<u32> = (1..3000).rev().collect();
        let got = bake_candidates(many, |_| true);
        assert_eq!(got.len(), 1024);
        assert_eq!(got.first(), Some(&2999));
        assert!(bake_candidates(vec![0, 0], |_| true).is_empty());
    }

    #[test]
    fn dynamic_slab_tail_trimming_releases_only_unused_suffix() {
        use super::State;
        let mut dynamic = vec![(0x1000, 1, 500, 128)];
        // Used 20 slots (500..520), 108 remain (520..628).
        assert!(State::trim_dynamic_tail(&mut dynamic, 0x1000, 1, 520, 108));
        assert_eq!(dynamic, vec![(0x1000, 1, 500, 20)]);
        // Unused full slab pops the entire entry.
        dynamic.push((0x1000, 1, 700, 128));
        assert!(State::trim_dynamic_tail(&mut dynamic, 0x1000, 1, 700, 128));
        assert_eq!(dynamic, vec![(0x1000, 1, 500, 20)]);
        // Non-matching heap id does not trim anything.
        assert!(!State::trim_dynamic_tail(&mut dynamic, 0x1000, 2, 510, 10));
        assert_eq!(dynamic, vec![(0x1000, 1, 500, 20)]);
    }

    #[test]
    fn viewport_bits_compares_floats_bitwise() {
        use super::viewport_bits;
        use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;
        let a = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 1920.0,
            Height: 1080.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let b = D3D12_VIEWPORT { TopLeftX: -0.0, ..a };
        let c = D3D12_VIEWPORT { MinDepth: f32::NAN, ..a };
        assert_eq!(viewport_bits(&a), viewport_bits(&a));
        assert_ne!(viewport_bits(&a), viewport_bits(&b));
        assert_eq!(viewport_bits(&c), viewport_bits(&c));
    }

    #[test]
    fn root_arg_cache_dedups_and_invalidates_cleanly() {
        use super::RootArgCache;
        let mut c = RootArgCache::default();
        // While invalid, every call reports dirty and does not populate.
        assert!(c.needs_u64(0, 0x1000));
        assert!(c.needs_u64(0, 0x1000));
        assert!(c.needs_constants(0, 0, &[1, 2, 3, 4]));

        // Once valid, first set is dirty, identical repeat is skipped, change is dirty.
        c.valid = true;
        assert!(c.needs_u64(3, 0x2000));
        assert!(!c.needs_u64(3, 0x2000));
        assert!(c.needs_u64(3, 0x3000));
        assert!(!c.needs_u64(3, 0x3000));
        // Out-of-range param always forces re-emit.
        assert!(c.needs_u64(64, 0x1000));

        assert!(c.needs_constants(0, 1, &[10, 20, 30]));
        assert!(!c.needs_constants(0, 1, &[10, 20, 30]));
        assert!(c.needs_constants(0, 1, &[10, 20, 31]));
        assert!(c.needs_constants(0, 2, &[10, 20, 31]));
        assert!(c.needs_constants(1, 5, &[7, 8]));
        assert!(!c.needs_constants(1, 5, &[7, 8]));
        // Out-of-range stage index always forces re-emit.
        assert!(c.needs_constants(2, 5, &[7, 8]));

        // Invalidation clears all tracked params/constants so next bind re-emits everything.
        c.invalidate();
        c.valid = true;
        assert!(c.needs_u64(3, 0x3000));
        assert!(c.needs_constants(0, 2, &[10, 20, 31]));
    }

    #[test]
    fn clamp_sync_narrows_between_batches_and_falls_back_on_untracked_writes() {
        use super::ClampSync;
        use crate::indirect::ClampPreSync;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
        };
        let cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
        let ps = D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
        let copy = D3D12_BARRIER_SYNC_COPY.0 as u32;

        let mut s = ClampSync::default();
        // First clamp on a list is always `All`.
        assert_eq!(s.classify(false, 0), ClampPreSync::All);
        assert_eq!(s.classify(true, 0), ClampPreSync::All);

        // After first clamp with no intervening writes -> `BudgetOnly`.
        s.synced_once = true;
        s.last_shadow_seq = 5;
        assert_eq!(s.classify(true, 5), ClampPreSync::BudgetOnly);
        // Switching to a fresh list (`list_already_clamped == false`) forces `All`.
        assert_eq!(s.classify(false, 5), ClampPreSync::All);

        // Untracked shadow_write_seq movement conservatively widens to `All`.
        assert_eq!(s.classify(true, 6), ClampPreSync::All);

        // Compute UAV write narrows to `Stages(COMPUTE)`.
        s.note_stage_write(cs);
        assert_eq!(s.classify(true, 6), ClampPreSync::Stages(cs));

        // Pixel UAV + copy write accumulate cleanly.
        s.note_stage_write(ps);
        s.note_copy_write();
        assert_eq!(s.classify(true, 7), ClampPreSync::Stages(cs | ps | copy));

        // Reset restores conservative `All`.
        s.reset();
        assert_eq!(s.classify(true, 7), ClampPreSync::All);
    }

    #[test]
    fn clamp_sync_leaves_copies_that_wait_for_themselves_out_of_the_wait() {
        use super::ClampSync;
        use crate::indirect::ClampPreSync;
        use windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        let cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;

        let mut s = ClampSync::default();
        // A copy before the list's first clamp: still `All`.
        s.note_synced_copy(0, 1);
        assert_eq!(s.classify(false, 1), ClampPreSync::All);

        // Clamped at write sequence 5.
        s.synced_once = true;
        s.last_shadow_seq = 5;
        // Copies alone (5 -> 6 -> 7): no wait for copies, only the budget's.
        s.note_synced_copy(5, 6);
        s.note_synced_copy(6, 7);
        assert_eq!(s.classify(true, 7), ClampPreSync::BudgetOnly);
        // A write after them that nothing accounts for widens to `All`.
        assert_eq!(s.classify(true, 8), ClampPreSync::All);

        // A write of an untracked path (7 -> 8) before a copy (8 -> 9): the
        // copy does not account for it, so `All` as before.
        let mut t = s;
        t.note_synced_copy(8, 9);
        assert_eq!(t.classify(true, 9), ClampPreSync::All);

        // A dispatch's writes and a copy: the wait is the dispatch's stage
        // alone, with no `COPY` in it (left out by `request_enhanced_global`
        // once a barrier of the title's waited for the dispatch).
        let mut u = s;
        u.note_stage_write(cs);
        u.note_synced_copy(7, 8);
        assert_eq!(u.classify(true, 8), ClampPreSync::Stages(cs));
        let (_, _, access_before, _) = crate::indirect::pre_sync_tuple(u.classify(true, 8));
        assert_eq!(
            access_before,
            windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32
        );

        // The old way (`note_copy_write`) keeps `COPY` in the wait.
        let mut v = s;
        v.note_stage_write(cs);
        v.note_copy_write();
        let (_, _, access_before, _) = crate::indirect::pre_sync_tuple(v.classify(true, 8));
        assert_ne!(
            access_before,
            windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32
        );
    }

    #[test]
    fn unknown_write_predicate_skips_readonly_and_non_memory_stages() {
        use super::unknown_write_needed;
        // Read-only pipeline (`!pipeline_writes_uav`): never unknown write even if picks == 0.
        assert!(!unknown_write_needed(false, false, false, false, false, 0, false));
        assert!(!unknown_write_needed(false, true, true, true, true, 0, false));
        // Quarantined BVH builder: never unknown write.
        assert!(!unknown_write_needed(true, true, true, true, true, 0, true));
        // `stores_by_address` without `uses_memory` (lowered to tracked root/table UAV):
        // no unknown write once `picks == 2` (NO).
        assert!(!unknown_write_needed(true, true, false, true, false, 2, false));
        assert!(!unknown_write_needed(true, false, false, true, false, 0, false));
        // `uses_memory && stores_by_address`: always unknown write.
        assert!(unknown_write_needed(true, false, true, true, false, 2, false));
        assert!(unknown_write_needed(true, true, true, true, false, 2, false));
        // `stores_buffer` with picked or unresolved `picks != 2`: unknown write.
        assert!(unknown_write_needed(true, true, false, false, false, 0, false));
        assert!(unknown_write_needed(true, true, false, false, false, 1, false));
        assert!(unknown_write_needed(true, true, false, false, true, 3, false));
        // `stores_buffer` with `picks == 2` (NO) and `!uses_memory`: exact tracking suffices!
        assert!(!unknown_write_needed(true, true, false, false, false, 2, false));
    }

    #[test]
    fn readable_srv_state_is_compute_legal_and_tracks_tested_depth() {
        use super::{DEPTH_READ, NON_PIXEL_SHADER_RESOURCE, SHADER_RESOURCE, readable_srv_state};
        // Compute command lists must strictly request `NON_PIXEL_SHADER_RESOURCE` (`0x40`)
        // and never include `PIXEL_SHADER_RESOURCE` (`0x80`) or `DEPTH_READ` (`0x20`).
        assert_eq!(NON_PIXEL_SHADER_RESOURCE, 0x40);
        assert_eq!(readable_srv_state(true, 0, false), (NON_PIXEL_SHADER_RESOURCE, false));
        let (compute_state, compute_hit) = readable_srv_state(true, 0x1000, true);
        assert_eq!(compute_state, NON_PIXEL_SHADER_RESOURCE);
        assert_eq!(compute_state & 0x80, 0);
        assert_eq!(compute_state & DEPTH_READ, 0);
        assert!(!compute_hit);

        // Graphics command lists use `SHADER_RESOURCE` (`0xC0`), adding `DEPTH_READ`
        // only when a non-zero read-only depth target matches the SRV.
        assert_eq!(readable_srv_state(false, 0, false), (SHADER_RESOURCE, false));
        assert_eq!(readable_srv_state(false, 0, true), (SHADER_RESOURCE, false));
        assert_eq!(readable_srv_state(false, 0x1000, false), (SHADER_RESOURCE, false));
        assert_eq!(
            readable_srv_state(false, 0x1000, true),
            (DEPTH_READ | SHADER_RESOURCE, true)
        );
    }

    #[test]
    fn bindless_sweep_needed_covers_cbv_raw_twins_without_strides() {
        use super::bindless_sweep_needed;
        assert!(!bindless_sweep_needed(false, false));
        // CBV Raw Twins shader accessing `ResourceDescriptorHeap` without `SLOT_STRIDES`.
        assert!(bindless_sweep_needed(false, true));
        // Already swept during `SLOT_STRIDES`: never trigger a second sweep.
        assert!(!bindless_sweep_needed(true, false));
        assert!(!bindless_sweep_needed(true, true));
    }

    #[test]
    fn empty_table_plan_fast_paths_with_zero_groups() {
        use super::TablePlan;
        let empty = TablePlan::new(&[], &[], &[], &[]);
        assert!(empty.groups.is_empty());
        assert!(empty.direct.is_empty());
    }

    #[test]
    fn a_table_with_a_constant_buffer_word_is_made_apart_unless_read_at_a_computed_offset() {
        use super::{ResourceType, RootType, TablePlan, UsedResource};
        use portside_shader::emit::{USER_TABLE_CBV, UserData};
        let entry = |kind, table_offset_dwords| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 2,
            slot: 1,
        };
        let used = [entry(ResourceType::Srv, 0), entry(ResourceType::Cbv, 16), entry(ResourceType::Cbv, 32)];
        // The first constant buffer at slot 2 of the table, three slots up to the last.
        let word = UserData { index: 4, slot: 1, root: RootType::Other(USER_TABLE_CBV), dword: 2 | 3 << 16 };
        let plan = TablePlan::new(&used, &[], &[word], &[]);
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(plan.groups[0].cbv_apart, Some((2, 3)));
        assert!(!plan.groups[0].cbv_computed);
        assert!(plan.groups[0].has_cbv);
        let computed = TablePlan::new(&used, &[], &[word], &[1]);
        assert!(computed.groups[0].cbv_computed);
        let without = TablePlan::new(&used, &[], &[], &[]);
        assert_eq!(without.groups[0].cbv_apart, None);
    }

    #[test]
    fn the_constant_buffer_word_is_the_apart_index_or_where_the_tables_base_says() {
        use super::State;
        let mut state = State::default();
        // A table made afresh whole at slot 64: its first constant buffer, at
        // slot 2 of it, is at 66 (what the shader's base plus offset gave).
        assert_eq!(state.table_cbv_word(false, &[(1, 64 * 32)], 1, 2 | 3 << 16), 66);
        // Made apart: the first's own index, whatever the table's base.
        state.cbv_apart.push((1, 500));
        assert_eq!(state.table_cbv_word(false, &[(1, 64 * 32)], 1, 2 | 3 << 16), 500);
        assert_eq!(state.table_cbv_word(false, &[(3, 64 * 32)], 3, 5 | 1 << 16), 69);
    }

    #[test]
    fn state_caches_invalidate_on_pipeline_heap_and_lifecycle_changes() {
        use super::{State, This};
        let mut state = State::default();
        assert!(state.cached_pipeline.is_none());
        assert!(state.heap_of_cache.get().is_none());
        assert_eq!(state.heap_hi[0].get(), 0);
        assert_eq!(state.heap_hi[1].get(), 0);
        assert!(!state.tested_depth_read);

        state.heap_hi[0].set(0x2000);
        state.heap_hi[1].set(0x4000);
        state.heap_of_cache.set(Some((0x1000, 0)));
        state.invalidate_heap_cache();
        assert!(state.heap_of_cache.get().is_none());
        assert_eq!(state.heap_hi[0].get(), 0);
        assert_eq!(state.heap_hi[1].get(), 0);

        let p1: This = std::ptr::without_provenance_mut(0x1000);
        let p2: This = std::ptr::without_provenance_mut(0x2000);
        let p3: This = std::ptr::without_provenance_mut(0x3000);
        state.set_pipeline(p1);
        assert_eq!(state.pipeline, 0x1000);
        state.set_pipeline(p2);
        assert_eq!(state.pipeline, 0x2000);
        assert!(state.cached_pipeline.is_none());

        state.heap_hi[0].set(0x5000);
        state.heap_of_cache.set(Some((0x5000, 0)));
        state.tested_depth_read = true;
        state.reset(p3);
        assert_eq!(state.pipeline, 0x3000);
        assert!(state.cached_pipeline.is_none());
        assert!(state.heap_of_cache.get().is_none());
        assert_eq!(state.heap_hi[0].get(), 0);
        assert!(!state.tested_depth_read);

        state.heap_hi[0].set(0x6000);
        state.heap_of_cache.set(Some((0x6000, 0)));
        state.tables_done();
        assert!(state.cached_pipeline.is_none());
        assert!(state.heap_of_cache.get().is_none());
        assert_eq!(state.heap_hi[0].get(), 0);
    }

    #[test]
    fn unify_heaps_skips_rebind_and_preserves_root_cache() {
        use super::{State, resolve_heap_slot};

        const V_TITLE: usize = 0x1000;
        const S_TITLE: usize = 0x2000;
        const V_COM: usize = 0xA000;
        const S_PRIMARY: usize = 0xB000;
        const V_FALLBACK: usize = 0xC000;
        const S_FALLBACK: usize = 0xD000;

        let mut state = State::default();
        assert_eq!(state.host_bound_heaps, [0, 0]);
        assert!(!state.host_heaps_set);

        // Initial bind of `[V_TITLE, S_TITLE]` resolves to `[V_COM, S_PRIMARY]` and binds.
        state.heaps = [V_TITLE, S_TITLE];
        let v = resolve_heap_slot(Some(V_COM), true, || Some(V_COM), || Some(V_FALLBACK));
        let s = resolve_heap_slot(Some(S_PRIMARY), true, || Some(S_PRIMARY), || Some(S_FALLBACK));
        let resolved = [v.unwrap_or(0), s.unwrap_or(0)];
        assert_eq!(resolved, [V_COM, S_PRIMARY]);
        assert!(state.commit_resolved_heaps(resolved));
        assert!(state.host_heaps_set);
        assert_eq!(state.host_heaps, [V_TITLE, S_TITLE]);
        assert_eq!(state.host_bound_heaps, [V_COM, S_PRIMARY]);

        // Populate live root signatures and root-argument caches.
        state.host_roots = [0x1111, 0x2222];
        state.root_cache[0].valid = true;
        state.root_cache[1].valid = true;
        assert!(state.root_cache[0].needs_u64(0, 0xCAFE));
        assert!(!state.root_cache[0].needs_u64(0, 0xCAFE));
        assert!(state.root_cache[1].needs_u64(1, 0xBEEF));
        assert!(!state.root_cache[1].needs_u64(1, 0xBEEF));

        // Title switches to view-only `[V_TITLE, 0]`: under unification it resolves
        // to `[V_COM, S_PRIMARY]`, matching `host_bound_heaps` -> skips `SetDescriptorHeaps`
        // and preserves `host_roots` + `root_cache`!
        state.heaps = [V_TITLE, 0];
        let v2 = resolve_heap_slot(Some(V_COM), true, || Some(V_COM), || Some(V_FALLBACK));
        let s2 = resolve_heap_slot(None, true, || Some(S_PRIMARY), || Some(S_FALLBACK));
        let resolved2 = [v2.unwrap_or(0), s2.unwrap_or(0)];
        assert_eq!(resolved2, [V_COM, S_PRIMARY]);
        assert!(!state.commit_resolved_heaps(resolved2));
        assert_eq!(state.host_heaps, [V_TITLE, 0]);
        assert_eq!(state.host_bound_heaps, [V_COM, S_PRIMARY]);
        assert_eq!(state.host_roots, [0x1111, 0x2222]);
        assert!(state.root_cache[0].valid);
        assert!(state.root_cache[1].valid);
        assert!(!state.root_cache[0].needs_u64(0, 0xCAFE));
        assert!(!state.root_cache[1].needs_u64(1, 0xBEEF));

        // With unification disabled (`PORTSIDE_UNIFY_HEAPS=0`), `[V_TITLE, 0]` falls
        // back to `[V_COM, S_FALLBACK]`, forcing a rebind + root-cache invalidation.
        let v3 = resolve_heap_slot(Some(V_COM), false, || Some(V_COM), || Some(V_FALLBACK));
        let s3 = resolve_heap_slot(None, false, || Some(S_PRIMARY), || Some(S_FALLBACK));
        let resolved3 = [v3.unwrap_or(0), s3.unwrap_or(0)];
        assert_eq!(resolved3, [V_COM, S_FALLBACK]);
        assert!(state.commit_resolved_heaps(resolved3));
        assert_eq!(state.host_bound_heaps, [V_COM, S_FALLBACK]);
        assert_eq!(state.host_roots, [0, 0]);
        assert!(!state.root_cache[0].valid);
        assert!(!state.root_cache[1].valid);

        // When no primary heap exists yet, unification cleanly falls back to host fallbacks.
        let v4 = resolve_heap_slot::<usize>(None, true, || None, || Some(V_FALLBACK));
        let s4 = resolve_heap_slot::<usize>(None, true, || None, || Some(S_FALLBACK));
        assert_eq!((v4, s4), (Some(V_FALLBACK), Some(S_FALLBACK)));
    }

    #[test]
    fn reset_title_keep_host_resets_title_state_and_preserves_host_caches() {
        use super::{
            DEFAULT_BLEND_BITS, DEFAULT_DEPTH_BOUNDS_BITS, DEPTH_READ, DefaultGraphicsRestore,
            DirectGroupSummary, DirectTableKey, FreshTable, IndexView, Root, State, TargetSet,
            This, VertexView, viewport_bits,
        };
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_INDEX_BUFFER_VIEW, D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

        let mut state = State::default();
        state.pipeline = 0x1000;
        state.heaps = [0xA000, 0xB000];

        // Populate title-logical state.
        state.heap_hi[0].set(0xA400);
        state.heap_hi[1].set(0xB400);
        state.heap_of_cache.set(Some((0xA020, 0)));
        state.direct_table_cache.insert(
            DirectTableKey {
                table: 0x00A6_AD00,
                plan_ptr: 0x5555,
                slot: 0,
                flags: 1,
                ..DirectTableKey::default()
            },
            DirectGroupSummary {
                cacheable: true,
                ..DirectGroupSummary::default()
            },
        );
        state.tested_depth_read = true;
        state.graphics.push(Root::Table(0x1100));
        state.compute.push(Root::View(0x2200));
        state.vertex[0] = VertexView { address: 0x3000, size: 64, stride: 16 };
        state.index = IndexView { address: 0x4000, size: 32, format: 57 };
        state.vb_clean_mask = 0x1;
        state.ib_clean = true;
        state.targets.push(0x5000);
        state.targets_square_512 = true;
        state.target_handles.push(0x5010);
        state.depth = 0x6000;
        state.depth_handle = 0x6010;
        state.depth_state = DEPTH_READ;
        state.depth_subresources = Some(crate::resource::TwinSubresources::All);
        state.targets_set = true;
        state.targets_prepared = Some((0x7000, 9, DEPTH_READ));
        state.topology = 4;
        state.topology_set = true;
        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 1920.0,
            Height: 1080.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let sc = RECT { left: 0, top: 0, right: 1920, bottom: 1080 };
        state.viewports.push(vp);
        state.scissors.push(sc);
        state.blend = Some([0.25, 0.5, 0.75, 1.0]);
        state.stencil = Some(7);
        state.depth_bounds = Some([0.1, 0.9]);
        state.ambient_tables.push((1, 64));

        // Populate live host command-list state and caches.
        state.host_heaps = [0xA000, 0xB000];
        state.host_bound_heaps = [0xAAA0, 0xBBB0];
        state.host_heaps_set = true;
        state.host_pipeline = 0x9000;
        state.host_roots = [0x9100, 0x9200];
        state.root_cache[0].valid = true;
        assert!(state.root_cache[0].needs_u64(2, 0xDEAD));
        let mut non_empty_targets = TargetSet::EMPTY;
        non_empty_targets.count = 1;
        non_empty_targets.rtvs[0] = (0x5555, (0x5000, [1, 2, 3, 4, 5, 6, 7]));
        state.host_targets = Some(non_empty_targets);
        state.host_targets_square_512 = true;
        state.host_topology = Some(4);
        state.host_viewports = Some(vec![viewport_bits(&vp)]);
        state.host_scissors = Some(vec![sc]);
        let blend_bits = [0.25f32, 0.5, 0.75, 1.0].map(f32::to_bits);
        state.host_blend = Some(blend_bits);
        state.host_stencil = Some(7);
        let bounds_bits = [0.1f32.to_bits(), 0.9f32.to_bits()];
        state.host_depth_bounds = Some(bounds_bits);
        let vb_view = D3D12_VERTEX_BUFFER_VIEW {
            BufferLocation: 0x3333_0000,
            SizeInBytes: 64,
            StrideInBytes: 16,
        };
        let ib_view = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: 0x4444_0000,
            SizeInBytes: 32,
            Format: DXGI_FORMAT(57),
        };
        state.bound_vb[0] = Some(vb_view);
        state.bound_ib = Some(ib_view);
        state.fresh_tables.insert((0x1100, 4, 0x99), FreshTable { first: 12, epoch: 3, ready: Vec::new() });
        state.dynamic_slab = (0xA000, 1, 100, 64);
        state.root_srv_slots.insert((0xA000, 0x8000), (50, 0, None));
        state.root_uav_slots.insert((0xA000, 0x9000), (51, 4, None));
        state.recording = 42;
        state.clamp_sync.synced_once = true;
        state.recent_arg_copies.record(77, std::sync::Weak::new());
        let old_rebinds = state.rebinds();

        // While title explicitly set all OM state, no default restoration is needed.
        assert_eq!(state.default_graphics_restore_needed(), DefaultGraphicsRestore::default());

        // Coalesced title-list boundary reset.
        state.reset_title_keep_host(0x2000);

        // Title-logical state is cleanly reset.
        assert_eq!(state.pipeline, 0x2000);
        assert!(state.cached_pipeline.is_none());
        assert_eq!(state.heaps, [0, 0]);
        assert_eq!(state.heap_hi[0].get(), 0);
        assert_eq!(state.heap_hi[1].get(), 0);
        assert!(state.heap_of_cache.get().is_none());
        assert!(state.direct_table_cache.entries.is_empty());
        assert!(!state.tested_depth_read);
        assert!(state.graphics.is_empty());
        assert!(state.compute.is_empty());
        assert_eq!(state.vertex[0], VertexView::default());
        assert_eq!(state.index, IndexView::default());
        assert_eq!(state.vb_clean_mask, 0);
        assert!(!state.ib_clean);
        assert!(state.targets.is_empty());
        assert!(!state.targets_square_512);
        assert!(state.target_handles.is_empty());
        assert_eq!(state.depth, 0);
        assert_eq!(state.depth_handle, 0);
        assert_eq!(state.depth_state, 0);
        assert!(state.depth_subresources.is_none());
        assert!(!state.targets_set);
        assert!(state.targets_prepared.is_none());
        assert_eq!(state.topology, 0);
        assert!(!state.topology_set);
        assert!(state.viewports.is_empty());
        assert!(state.scissors.is_empty());
        assert!(state.blend.is_none());
        assert!(state.stencil.is_none());
        assert!(state.depth_bounds.is_none());
        assert!(state.ambient_tables.is_empty());
        assert_ne!(state.rebinds().heaps, old_rebinds.heaps);
        assert_ne!(state.rebinds().ia, old_rebinds.ia);
        assert_ne!(state.rebinds().tables, old_rebinds.tables);
        assert_ne!(state.rebinds().views, old_rebinds.views);
        assert_ne!(state.rebinds().constants, old_rebinds.constants);

        // Live host command-list state and caches are preserved intact.
        assert_eq!(state.host_heaps, [0xA000, 0xB000]);
        assert_eq!(state.host_bound_heaps, [0xAAA0, 0xBBB0]);
        assert!(state.host_heaps_set);
        assert_eq!(state.host_pipeline, 0x9000);
        assert_eq!(state.host_roots, [0x9100, 0x9200]);
        assert!(state.root_cache[0].valid);
        assert!(!state.root_cache[0].needs_u64(2, 0xDEAD));
        assert!(state.host_targets == Some(non_empty_targets));
        assert!(state.host_targets_square_512);
        assert_eq!(state.host_topology, Some(4));
        assert_eq!(state.host_viewports, Some(vec![viewport_bits(&vp)]));
        assert_eq!(state.host_scissors, Some(vec![sc]));
        assert_eq!(state.host_blend, Some(blend_bits));
        assert_eq!(state.host_stencil, Some(7));
        assert_eq!(state.host_depth_bounds, Some(bounds_bits));
        assert_eq!(state.bound_vb[0], Some(vb_view));
        assert_eq!(state.bound_ib, Some(ib_view));
        assert!(state.fresh_tables.contains_key(&(0x1100, 4, 0x99)));
        assert_eq!(state.dynamic_slab, (0xA000, 1, 100, 64));
        assert!(state.root_srv_slots.contains_key(&(0xA000, 0x8000)));
        assert!(state.root_uav_slots.contains_key(&(0xA000, 0x9000)));
        assert_eq!(state.recording, 42);
        assert!(state.clamp_sync.synced_once);
        assert_eq!(state.recent_arg_copies.front_id(), Some(77));

        // Default-state restoration guard flags all four non-default host OM states
        // until the new title list binds them or they are restored to D3D12 defaults.
        assert_eq!(
            state.default_graphics_restore_needed(),
            DefaultGraphicsRestore {
                stencil: true,
                blend: true,
                depth_bounds: true,
                targets: true,
            }
        );

        // Once host state reflects D3D12 defaults, no restoration is requested.
        state.host_stencil = Some(0);
        state.host_blend = Some(DEFAULT_BLEND_BITS);
        state.host_depth_bounds = Some(DEFAULT_DEPTH_BOUNDS_BITS);
        state.host_targets = Some(TargetSet::EMPTY);
        assert_eq!(state.default_graphics_restore_needed(), DefaultGraphicsRestore::default());

        // Full `State::reset` clears `host_bound_heaps`, `host_heaps_set`, and host caches.
        state.dynamic_slab = (0, 0, 0, 0);
        let next_pso: This = std::ptr::without_provenance_mut(0x3000);
        state.reset(next_pso);
        assert_eq!(state.pipeline, 0x3000);
        assert_eq!(state.host_heaps, [0, 0]);
        assert_eq!(state.host_bound_heaps, [0, 0]);
        assert!(!state.host_heaps_set);
        assert!(state.host_targets.is_none());
        assert!(!state.host_targets_square_512);
        assert!(state.direct_table_cache.entries.is_empty());
        assert_eq!(state.recent_arg_copies.front_id(), None);
    }

    #[test]
    fn direct_table_cache_hits_misses_and_invalidates_cleanly() {
        use super::{DirectGroupSummary, DirectTableCache, DirectTableKey, State};

        let base_key = DirectTableKey {
            table: 0x00A6_AD00,
            plan_ptr: 0x1000,
            group_idx: 0,
            slot: 0,
            flags: 0b11, // compute = true, stores = true
            words_hash: 0xCAFE_BABE_1234_5678,
            list_epoch: (1u64 << 32) | 5,
            gpu_epoch: 2,
            tested_depth: 0,
            heaps: [0xA000, 0xB000],
            heaps_rebind: 1,
            forgot_seq: 3,
            frame: 42,
        };
        let make_summary = |depth_read: bool| {
            let mut s = DirectGroupSummary {
                cacheable: true,
                depth_read,
                ..DirectGroupSummary::default()
            };
            s.uav_buf_writes.push((0x4000_0000, 4096));
            s.uav_buf_writes.push((0x4000_2000, 8192));
            s.uav_tex_writes.push(0x9000);
            s.texture_slots.push(17);
            s.texture_slots.push(19);
            s
        };

        let mut cache = DirectTableCache::default();
        assert!(cache.find(&base_key).is_none());
        cache.insert(base_key, make_summary(true));

        // Exact match hits and preserves all side-effect summary metadata.
        let hit = cache.find(&base_key).expect("exact key should hit");
        assert!(hit.depth_read);
        assert_eq!(&*hit.uav_buf_writes, &[(0x4000_0000, 4096), (0x4000_2000, 8192)]);
        assert_eq!(&*hit.uav_tex_writes, &[0x9000]);
        assert_eq!(&*hit.texture_slots, &[17, 19]);

        // Any single key dimension changing must miss cleanly.
        assert!(cache.find(&DirectTableKey { table: 0x00A6_AE00, ..base_key }).is_none());
        assert!(cache.find(&DirectTableKey { plan_ptr: 0x2000, ..base_key }).is_none());
        assert!(cache.find(&DirectTableKey { group_idx: 1, ..base_key }).is_none());
        assert!(cache.find(&DirectTableKey { slot: 1, ..base_key }).is_none());
        assert!(cache.find(&DirectTableKey { flags: 0b10, ..base_key }).is_none());
        assert!(cache.find(&DirectTableKey { flags: 0b01, ..base_key }).is_none());
        assert!(cache.find(&DirectTableKey { words_hash: base_key.words_hash ^ 1, ..base_key }).is_none());
        assert!(cache.find(&DirectTableKey { list_epoch: base_key.list_epoch + 1, ..base_key }).is_none());
        assert!(cache.find(&DirectTableKey { gpu_epoch: base_key.gpu_epoch + 1, ..base_key }).is_none());
        assert!(cache.find(&DirectTableKey { tested_depth: 0x7777, ..base_key }).is_none());
        assert!(cache.find(&DirectTableKey { heaps: [0xA000, 0xC000], ..base_key }).is_none());
        assert!(cache.find(&DirectTableKey { heaps_rebind: 2, ..base_key }).is_none());
        assert!(cache.find(&DirectTableKey { forgot_seq: 4, ..base_key }).is_none());
        assert!(cache.find(&DirectTableKey { frame: 43, ..base_key }).is_none());

        // Per-slot invalidation drops only the rebound `(compute, slot)` while keeping
        // static slots like compute `s0` hot.
        let cs_s1 = DirectTableKey { group_idx: 1, slot: 1, table: 0x00B0_0000, ..base_key };
        let gfx_s0 = DirectTableKey { flags: 0b00, table: 0x00C0_0000, ..base_key };
        cache.insert(cs_s1, make_summary(false));
        cache.insert(gfx_s0, make_summary(false));
        assert_eq!(cache.entries.len(), 3);

        cache.invalidate_slot(true, 1);
        assert!(cache.find(&cs_s1).is_none());
        assert!(cache.find(&base_key).is_some());
        assert!(cache.find(&gfx_s0).is_some());

        cache.invalidate_slot(false, 0);
        assert!(cache.find(&gfx_s0).is_none());
        assert!(cache.find(&base_key).is_some());

        // Updating the same `(plan_ptr, group_idx, slot, compute)` replaces in place.
        let updated = DirectTableKey { list_epoch: base_key.list_epoch + 1, ..base_key };
        cache.insert(updated, make_summary(false));
        assert_eq!(cache.entries.len(), 1);
        assert!(cache.find(&base_key).is_none());
        assert!(!cache.find(&updated).expect("updated key should hit").depth_read);

        // Ring eviction caps entries at `DirectTableCache::CAP` (8) in FIFO order.
        cache.clear();
        let keys: Vec<_> = (0..(DirectTableCache::CAP + 2))
            .map(|i| DirectTableKey {
                plan_ptr: 0x1000 + i * 0x100,
                table: 0x10_0000 + (i as u64) * 0x1000,
                ..base_key
            })
            .collect();
        for &k in &keys[..DirectTableCache::CAP] {
            cache.insert(k, make_summary(false));
        }
        assert_eq!(cache.entries.len(), DirectTableCache::CAP);
        // 9th insert evicts slot 0; 10th insert evicts slot 1.
        cache.insert(keys[DirectTableCache::CAP], make_summary(false));
        assert_eq!(cache.entries.len(), DirectTableCache::CAP);
        assert!(cache.find(&keys[0]).is_none());
        assert!(cache.find(&keys[1]).is_some());
        assert!(cache.find(&keys[DirectTableCache::CAP]).is_some());
        cache.insert(keys[DirectTableCache::CAP + 1], make_summary(false));
        assert!(cache.find(&keys[1]).is_none());
        assert!(cache.find(&keys[2]).is_some());
        assert!(cache.find(&keys[DirectTableCache::CAP + 1]).is_some());

        // `State` root updates and lifecycle resets invalidate cleanly.
        let mut state = State::default();
        state.direct_table_cache.insert(base_key, make_summary(false));
        state.direct_table_cache.insert(cs_s1, make_summary(false));
        // Changing compute `s1` leaves static compute `s0` cached.
        state.set_table(true, 1, 0x00B1_0000);
        assert!(state.direct_table_cache.find(&cs_s1).is_none());
        assert!(state.direct_table_cache.find(&base_key).is_some());
        // Changing compute `s0` invalidates `s0`.
        state.set_view(true, 0, 0x00D0_0000);
        assert!(state.direct_table_cache.find(&base_key).is_none());

        // `copied`, `synced`, `tables_done`, `reset_title_keep_host`, and `reset` all clear the cache.
        let clear_fns: [fn(&mut State); 5] = [
            State::copied,
            State::synced,
            State::tables_done,
            |s| s.reset_title_keep_host(0x3000),
            |s| s.reset(std::ptr::without_provenance_mut(0x4000)),
        ];
        for clear_fn in clear_fns {
            state.direct_table_cache.insert(base_key, make_summary(false));
            assert!(state.direct_table_cache.find(&base_key).is_some());
            clear_fn(&mut state);
            assert!(state.direct_table_cache.entries.is_empty());
        }
        // `set_constants` on a cached slot invalidates that slot.
        state.direct_table_cache.insert(base_key, make_summary(false));
        state.set_constants(true, 0, &[1, 2, 3], 0);
        assert!(state.direct_table_cache.find(&base_key).is_none());
    }

    #[test]
    fn recent_arg_copies_inserts_dedups_evicts_and_merges_ahead_of_global() {
        use super::RecentArgCopies;
        use std::sync::Arc;

        let mut ring: RecentArgCopies<std::sync::Weak<u32>> = RecentArgCopies::default();
        assert_eq!(ring.front_id(), None);

        // Keep backing `Arc`s alive for IDs 1..=10.
        let mut arcs: Vec<Option<Arc<u32>>> = (0..=10u32).map(|v| Some(Arc::new(v))).collect();
        let weak = |arcs: &[Option<Arc<u32>>], id: u64| Arc::downgrade(arcs[id as usize].as_ref().unwrap());
        let upgrade = |w: &std::sync::Weak<u32>| w.upgrade().map(|a| *a);

        // MRU insertion order: newest at front.
        ring.record(1, weak(&arcs, 1));
        ring.record(2, weak(&arcs, 2));
        ring.record(3, weak(&arcs, 3));
        assert_eq!(ring.front_id(), Some(3));
        assert_eq!(ring.merge_with(99, 8, upgrade, std::iter::empty()), vec![(3, 3), (2, 2), (1, 1)]);

        // Deduplication promotes existing ID to front without duplicating.
        ring.record(1, weak(&arcs, 1));
        assert_eq!(ring.front_id(), Some(1));
        assert_eq!(ring.len, 3);
        assert_eq!(ring.merge_with(99, 8, upgrade, std::iter::empty()), vec![(1, 1), (3, 3), (2, 2)]);

        // LRU eviction past `CAP = 8`: insert 4..=10, keeping the 8 newest in MRU order.
        for id in 4..=10u64 {
            ring.record(id, weak(&arcs, id));
        }
        assert_eq!(ring.len, RecentArgCopies::<std::sync::Weak<u32>>::CAP);
        assert_eq!(ring.front_id(), Some(10));
        // Before 4..=10, order was [1, 3, 2]; pushing 7 new IDs evicts [3, 2] and keeps [10..=4, 1].
        let got_ids: Vec<u64> = ring
            .merge_with(99, 16, upgrade, std::iter::empty())
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(got_ids, [10, 9, 8, 7, 6, 5, 4, 1]);

        // Dead `Weak` entries are pruned and compacted during `merge_with`.
        arcs[9] = None;
        arcs[4] = None;
        let compacted_ids: Vec<u64> = ring
            .merge_with(99, 16, upgrade, std::iter::empty())
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(compacted_ids, [10, 8, 7, 6, 5, 1]);
        assert_eq!(ring.len, 6);

        // Local entries merge AHEAD of global entries, filtering `first_id` and deduplicating.
        let global = [(100, 100), (8, 8), (101, 101), (7, 7), (102, 102), (103, 103)];
        let merged_16 = ring.merge_with(7, 15, upgrade, global);
        assert_eq!(
            merged_16,
            [
                (10, 10),
                (8, 8),
                (6, 6),
                (5, 5),
                (1, 1),
                (100, 100),
                (101, 101),
                (102, 102),
                (103, 103),
            ]
        );

        // Dynamic `limit` clamping honors both `SOURCES = 8` (`limit = 7`) and
        // `crate::indirect::batch::SOURCES - 1` (`15` after W9-9).
        let merged_8 = ring.merge_with(7, 7, upgrade, global);
        assert_eq!(
            merged_8,
            [(10, 10), (8, 8), (6, 6), (5, 5), (1, 1), (100, 100), (101, 101)]
        );
        let dyn_limit = crate::indirect::batch::SOURCES.saturating_sub(1);
        let many_global = (200..240u64).map(|id| (id, id as u32));
        let merged_dyn = ring.merge_with(7, dyn_limit, upgrade, many_global);
        assert_eq!(merged_dyn.len(), dyn_limit);
        assert_eq!(&merged_dyn[..5], &[(10, 10), (8, 8), (6, 6), (5, 5), (1, 1)]);
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }
}
