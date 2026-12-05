//! The title's buffer copies, done on the card at their place in the list
//! (`PORTSIDE_COPIES_IN_PLACE`, on by default; `0`: all at submission, on the
//! CPU, as before).
//!
//! A buffer copy was done in title memory when its list was submitted, before
//! any draw of the submission ran, and the host copies refreshed after it.
//! That is another order than the list's: draws ahead of the copy read what
//! it put; of two copies to the same bytes with a draw behind each, both
//! draws read the second; a source that a dispatch of the same submission
//! writes first was read as it was before it; and a destination the
//! submissions in the air still read changed under them (where its host copy
//! has one side only, `crate::shadow::card_all`).
//!
//! Now the list copies, in the destination's host copy: out of the source's
//! host copy where shaders write that one, else out of upload memory of the
//! list that takes the source's bytes when the list is submitted (a source
//! shaders never wrote is the title's CPU's, or a copy's put there earlier in
//! the submission). What is written there is a shader's write from then on:
//! the bytes are declared, and what the card made of them is put into title
//! memory before the title is told of the submission.
//!
//! Title memory takes the copy at submission as well, as it did: fills of
//! upload memory, textures and host copies that lie over the same bytes read
//! it there. The reference of the destination's host copy takes the same
//! bytes ([`Shadow::placed_copy`]), so what the landing finds is what the card
//! made of them afterwards (a counter copied to zero and counted up; a source
//! that a shader wrote in between), and nothing is sent up over it. Where
//! flights in the air may write the source or the destination this is left to
//! the landing: what they wrote is not in title memory yet, and what they
//! will put there must not stand over this copy's bytes. If a step of the
//! submission reads the destination on the CPU, it waits for them instead
//! ([`Placed::waits`]).
//!
//! Copies to memory that has no host copy yet are done as before: nothing on
//! the card has read or written it. So are those of more than 8 MiB out of
//! memory shaders do not write (streaming).

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_COPIES_IN_PLACE").is_none_or(|v| v != "0"))
}

/// The most bytes copied out of memory shaders do not write.
const MOST: usize = 8 << 20;

/// Whether a copy out of title memory in place (`crate::port`, the title's
/// 32-bit graphics heap the card reads where the title has it) is made by the
/// card out of that memory at its place in the list (`PORTSIDE_PLACED_FROM_IN_PLACE`,
/// on by default; `0`: out of upload memory given the source's bytes at
/// submission, as before).
///
/// At submission is too early for it: nothing tells what the flights in the
/// air write in place (the skinning passes write anywhere in that heap), nor
/// what the title's CPU still writes there before the card comes to the copy
/// (on the console the card reads it then). With the line sync off
/// (`PORTSIDE_LINE_CARD_SYNC`) submissions are prepared while the card still
/// draws the frame before, and a copy made of those bytes put stale data under
/// a character for one frame (jsync, 4 Dec: Jason's face and arm dark and
/// speckled, run js-off-3 r099-0101). The card reads the source when it gets
/// to the copy, as the title's commands say.
pub(crate) fn from_in_place() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_PLACED_FROM_IN_PLACE").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: copies at their place, their bytes, those
/// out of a host copy, texture copies out of one, copies out of title memory
/// in place ([`from_in_place`]), and copies into it (left to submission).
pub(super) static STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What the CPU does at submission for a copy at its place in a list.
pub(super) struct Placed {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
    /// The destination's host copy.
    pub(super) shadow: std::sync::Arc<Shadow>,
    /// Upload memory the list copies from, to be given the source's bytes.
    pub(super) from: Option<usize>,
}

impl Placed {
    /// Whether flights that write `written` are waited for.
    pub(super) fn waits(&self, written: &[(usize, usize)]) -> Waits {
        let source = touches(written, self.src, self.src + self.len);
        if source && self.from.is_some() {
            return Waits::Yes;
        }
        match source || touches(written, self.dst, self.dst + self.len) {
            true => Waits::ForReaders,
            false => Waits::No,
        }
    }

    /// At submission, in the order of the steps: the list's upload memory
    /// takes the source's bytes and, if `free` (no flight in the air may write
    /// source or destination), title memory at the destination does. Gives
    /// the bytes if it took them.
    pub(super) fn prepare(&self, free: bool) -> Option<Vec<u8>> {
        if self.len == 0 {
            return free.then(Vec::new);
        }
        if !free {
            if let Some(to) = self.from {
                // Direct copy into the list's upload memory without an intermediate buffer.
                copy_mapped(to as *mut u8, self.src as *const u8, self.len, false);
            }
            return None;
        }
        // Avoid pre-zeroing up to 8 MiB when the common bulk read initializes every byte.
        let mut bytes: Vec<u8> = Vec::with_capacity(self.len);
        #[cfg(feature = "diagnostics")]
        let fast = crate::copystat::mode() == 0;
        #[cfg(not(feature = "diagnostics"))]
        let fast = true;
        if fast && read(self.src as *const u8, bytes.as_mut_ptr(), self.len) {
            // SAFETY: `read` initialized every byte of `0..self.len`.
            unsafe { bytes.set_len(self.len) };
        } else {
            bytes.resize(self.len, 0);
            // (What is not there reads as zeros, as any copy's source.)
            copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
        }
        if let Some(to) = self.from {
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
        }
        let whole = copy_mapped_all(self.dst as *mut u8, bytes.as_ptr(), self.len, true);
        crate::watch::wrote(self.dst, self.len);
        if whole {
            return Some(bytes);
        }
        // Title memory that is not all there was left alone.
        let mut there: Vec<u8> = Vec::with_capacity(self.len);
        if read(self.dst as *const u8, there.as_mut_ptr(), self.len) {
            // SAFETY: `read` initialized every byte of `0..self.len`.
            unsafe { there.set_len(self.len) };
            (there == bytes).then_some(bytes)
        } else {
            None
        }
    }
}

/// Whether a copy waits for flights before its submission is prepared: not;
/// yes, as it takes a source on the CPU that they may write; or only if
/// another step of the submission reads its destination on the CPU.
pub(super) enum Waits {
    No,
    ForReaders,
    Yes,
}

/// Whether a step of `runs` reads one of `ranges` on the CPU.
pub(super) fn read_by(runs: &[&HostList], mut ranges: Vec<(usize, usize)>) -> bool {
    const READS: u16 = STEP_COPY | STEP_FILL | STEP_TEXTURE | STEP_PLANE | STEP_HOST | STEP_PLACED;
    join_ranges(&mut ranges, []);
    runs.iter().any(|list| {
        list.has_steps(READS)
            && list.deferred().copies.iter().any(|step| match step {
                &Step::Copy(_, src, len) | &Step::Fill(_, src, len, _) => touches(&ranges, src, src + len),
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    touches(&ranges, at, at + len)
                }
                &Step::Plane((at, len), _) => touches(&ranges, at, at.saturating_add(len)),
                Step::Host(_, (from, to)) => touches(&ranges, *from, *to),
                Step::Placed(p) => p.from.is_some() && touches(&ranges, p.src, p.src + p.len),
                _ => false,
            })
    })
}

pub(super) fn enhanced_barriers(host: &Host) -> bool {
    static ENHANCED: OnceLock<bool> = OnceLock::new();
    *ENHANCED.get_or_init(|| {
        if std::env::var_os("PORTSIDE_TARGETED_BARRIERS").is_some_and(|v| v == "0") {
            return false;
        }
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    })
}

/// Emits one or more scoped Enhanced global barriers in a single `Barrier` call
/// when supported, or a single legacy aliasing+UAV barrier pair otherwise.
/// Uses the cached `list7` interface when provided to avoid per-barrier COM `QueryInterface`.
///
/// # Safety
/// An open list.
pub(super) unsafe fn global_barriers(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    list7: Option<&ID3D12GraphicsCommandList7>,
    barriers: &[D3D12_GLOBAL_BARRIER],
) {
    if barriers.is_empty() {
        return;
    }
    // SAFETY: the caller's.
    unsafe {
        if enhanced_barriers(host) {
            let cast;
            let l7 = match list7 {
                Some(l) => Some(l),
                None => {
                    cast = list.cast::<ID3D12GraphicsCommandList7>().ok();
                    cast.as_ref()
                }
            };
            if let Some(list7) = l7 {
                list7.Barrier(&[D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                    NumBarriers: barriers.len() as u32,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pGlobalBarriers: barriers.as_ptr(),
                    },
                }]);
                return;
            }
        }
        let alias = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        list.ResourceBarrier(&[alias, uav]);
    }
}

/// Emits a scoped Enhanced global barrier when supported, or a legacy aliasing+UAV barrier.
/// Uses the cached `list7` interface when provided to avoid per-barrier COM `QueryInterface`.
///
/// # Safety
/// An open list.
pub(super) unsafe fn global_barrier(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    list7: Option<&ID3D12GraphicsCommandList7>,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) {
    let all = [D3D12_GLOBAL_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
    }];
    // SAFETY: the caller's.
    unsafe { global_barriers(host, list, list7, &all) };
}

/// Prior buffer work (shader reads/writes, IA/indirect reads, earlier copies)
/// finishes and is visible to upcoming copy source reads and destination writes.
///
/// Emits two stage-scoped Enhanced global barriers in ONE `Barrier()` call
/// (separating `COPY_SOURCE` and `COPY_DEST` because D3D12 Enhanced Barriers
/// forbid combining `COPY_SOURCE | COPY_DEST` in a single access mask or
/// pairing `ACCESS_COMMON` with `SYNC_COPY`) so only `SYNC_COPY` waits while
/// unrelated render-target/depth/shading stages are never stalled behind it.
unsafe fn wait_before_copy(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    list7: Option<&ID3D12GraphicsCommandList7>,
    is_compute: bool,
) {
    let write_sync = if is_compute {
        D3D12_BARRIER_SYNC_COMPUTE_SHADING
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
    } else {
        D3D12_BARRIER_SYNC_ALL_SHADING
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
    };
    let rw_sync = if is_compute {
        write_sync | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT
    } else {
        write_sync
            | D3D12_BARRIER_SYNC_VERTEX_SHADING
            | D3D12_BARRIER_SYNC_INDEX_INPUT
            | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT
    };
    let write_access =
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST;
    let rw_access = if is_compute {
        write_access
            | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
            | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
            | D3D12_BARRIER_ACCESS_COPY_SOURCE
    } else {
        write_access
            | D3D12_BARRIER_ACCESS_VERTEX_BUFFER
            | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
            | D3D12_BARRIER_ACCESS_INDEX_BUFFER
            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
            | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
            | D3D12_BARRIER_ACCESS_COPY_SOURCE
    };
    let barriers = [
        // RAW: prior UAV/copy writes visible to copy source reads.
        D3D12_GLOBAL_BARRIER {
            SyncBefore: write_sync,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: write_access,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
        },
        // WAR + WAW: prior buffer reads and writes finish before copy dest writes.
        D3D12_GLOBAL_BARRIER {
            SyncBefore: rw_sync,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: rw_access,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_DEST,
        },
    ];
    // SAFETY: caller guarantees `list` is open.
    unsafe { global_barriers(host, list, list7, &barriers) };
}

/// Prior shader/copy writes finish and are visible to an upcoming copy read
/// (`record_place_source` snapshotting a shader-written buffer into a fresh target).
unsafe fn wait_before_copy_read(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    list7: Option<&ID3D12GraphicsCommandList7>,
    is_compute: bool,
) {
    let sync_before = if is_compute {
        D3D12_BARRIER_SYNC_COMPUTE_SHADING
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
    } else {
        D3D12_BARRIER_SYNC_ALL_SHADING
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
    };
    // SAFETY: caller guarantees `list` is open.
    unsafe {
        global_barrier(
            host,
            list,
            list7,
            sync_before,
            D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST,
            D3D12_BARRIER_ACCESS_COPY_SOURCE,
        );
    }
}

/// A copy write finishes and is visible to subsequent buffer consumers
/// (shaders, IA vertex/index fetch, ExecuteIndirect, and copy reads) without
/// stalling unrelated render-target/depth-stencil/resolve sync scopes.
unsafe fn wait_after_copy_write(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    list7: Option<&ID3D12GraphicsCommandList7>,
    is_compute: bool,
) {
    let (sync_after, access_after) = if is_compute {
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING
                | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT
                | D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
                | D3D12_BARRIER_ACCESS_COPY_SOURCE,
        )
    } else {
        // Note: `D3D12_BARRIER_SYNC_VERTEX_SHADING` is included explicitly alongside
        // `ALL_SHADING` because `D3D12_BARRIER_ACCESS_VERTEX_BUFFER` requires
        // `VERTEX_SHADING` or `DRAW` under D3D12 Enhanced Barriers validation.
        (
            D3D12_BARRIER_SYNC_ALL_SHADING
                | D3D12_BARRIER_SYNC_VERTEX_SHADING
                | D3D12_BARRIER_SYNC_INDEX_INPUT
                | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT
                | D3D12_BARRIER_SYNC_COPY,
            D3D12_BARRIER_ACCESS_VERTEX_BUFFER
                | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
                | D3D12_BARRIER_ACCESS_INDEX_BUFFER
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT
                | D3D12_BARRIER_ACCESS_COPY_SOURCE,
        )
    };
    // SAFETY: caller guarantees `list` is open.
    unsafe {
        global_barrier(
            host,
            list,
            list7,
            D3D12_BARRIER_SYNC_COPY,
            sync_after,
            D3D12_BARRIER_ACCESS_COPY_DEST,
            access_after,
        );
    }
}

/// A copy read finishes before subsequent GPU work writes the source buffer.
unsafe fn wait_after_copy_read(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    list7: Option<&ID3D12GraphicsCommandList7>,
    is_compute: bool,
) {
    let sync_after = if is_compute {
        D3D12_BARRIER_SYNC_COMPUTE_SHADING
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
    } else {
        D3D12_BARRIER_SYNC_ALL_SHADING
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW
    };
    // SAFETY: caller guarantees `list` is open.
    unsafe {
        global_barrier(
            host,
            list,
            list7,
            D3D12_BARRIER_SYNC_COPY,
            sync_after,
            D3D12_BARRIER_ACCESS_COPY_SOURCE,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST,
        );
    }
}

/// Ends an active placed-copy phase on `list`, emitting a single
/// [`wait_after_copy_write`] if any placed copies ran since the last non-copy
/// GPU command.
///
/// # Safety
/// `list` must be open.
pub(super) unsafe fn flush_copy_phase(host: &Host, list: &HostList) {
    if list.exit_copy_phase_flag() {
        // SAFETY: `list` is open per caller contract.
        unsafe { wait_after_copy_write(host, &list.list, list.list7(), list.is_compute()) };
    }
}

/// The host copy of `[src, src + len)` if shaders write it: what it holds at
/// a place in a list is not what title memory holds at submission.
fn shaders_own(src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    crate::shadow::peek(src as u64, len as u64).filter(|s| s.written() && !s.in_place())
}

/// The shadow of `[src, src + len)` if it is title memory in place and the
/// card is to read it at the copy's place ([`from_in_place`]).
fn in_place_source(src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    if !from_in_place() {
        return None;
    }
    crate::shadow::peek(src as u64, len as u64).filter(|s| s.in_place())
}

impl HostList {
    /// Copies `len` bytes of title memory at `src` to `dst`, at this place of
    /// the list (see the file). `false` if it is to be done at submission.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        if !on() {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(to) = crate::shadow::peek(dst as u64, len as u64) else {
            return false;
        };
        if to.in_place() {
            // (Done at submission by the CPU, into title memory the card reads.)
            STATS[5].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let own_in_place = match shaders_own(src, len) {
            Some(own) => Some((own, false)),
            None => in_place_source(src, len).map(|s| (s, true)),
        };
        let in_place = own_in_place.as_ref().is_some_and(|o| o.1);
        let own = own_in_place.map(|o| o.0);
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST => match self.scratch_at(len as u64) {
                Some(scratch) => Some(scratch),
                None => return false,
            },
            None => return false,
        };
        let at = to.offset(dst as u64);
        let (src_ptr, src_off, same_buffer) = match (&own, &scratch) {
            (Some(from), _) => (
                from.buffer.as_raw() as usize,
                from.offset(src as u64),
                from.buffer.as_raw() == to.buffer.as_raw(),
            ),
            (None, Some((from, offset, _))) => (from.as_raw() as usize, *offset, false),
            (None, None) => return false,
        };
        let between = if same_buffer {
            match self.place_between(len as u64) {
                Some(b) => Some(b),
                None => return false,
            }
        } else {
            None
        };
        // What the title's CPU wrote around and under it so far goes first.
        to.refresh(self, dst as u64, len as u64);
        if let Some(from) = &own {
            if in_place {
                // (Nothing to bring up to date: it is title memory. The list
                // holds it till it is reset.)
                self.keep_shadow(from);
            } else {
                from.refresh(self, src as u64, len as u64);
            }
        }
        let dst_ptr = to.buffer.as_raw() as usize;
        if barrier_batch_on() {
            self.flush_barriers_keep_copy_phase();
            if self.enter_copy_phase(src_ptr, src_off, dst_ptr, at, len as u64) {
                // SAFETY: an open list.
                unsafe { wait_before_copy(host, &self.list, self.list7(), self.is_compute()) };
            }
        } else {
            // SAFETY: an open list.
            unsafe { wait_before_copy(host, &self.list, self.list7(), self.is_compute()) };
        }
        // SAFETY: an open list; live buffers (the list holds the copies, its
        // scratch memory, and the pooled `between` buffer), ranges inside them.
        match (&own, &scratch) {
            (Some(from), _) => {
                if let Some(between) = between {
                    unsafe {
                        // `between` rests in `COMMON` between uses; transition explicitly so
                        // repeated pooled copies in the same list synchronize cleanly.
                        self.list.ResourceBarrier(&[transition(
                            &between,
                            D3D12_RESOURCE_STATE_COMMON,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                        self.list.CopyBufferRegion(&between, 0, &from.buffer, src_off, len as u64);
                        self.list.ResourceBarrier(&[transition(
                            &between,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                        self.list.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                        self.list.ResourceBarrier(&[transition(
                            &between,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_COMMON,
                        )]);
                    }
                } else {
                    unsafe { self.list.CopyBufferRegion(&to.buffer, at, &from.buffer, src_off, len as u64) };
                }
                STATS[if in_place { 4 } else { 2 }].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, _))) => unsafe {
                self.list.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
            },
            (None, None) => return false,
        }
        if !barrier_batch_on() {
            // SAFETY: an open list.
            unsafe { wait_after_copy_write(host, &self.list, self.list7(), self.is_compute()) };
        }
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        to.gpu_writes(self, dst as u64, len as u64);
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Placed(Placed {
            dst,
            src,
            len,
            shadow: to,
            from: scratch.map(|s| s.2 as usize),
        }));
        self.note_step(STEP_PLACED);
        deferred.title_written();
        self.changed_something();
        true
    }

    /// Records the copy of `[src, src + len)` from shader-written `from` into
    /// `between` (entering in `COMMON`, returning in `COPY_SOURCE`).
    fn record_place_source(
        &self,
        host: &Host,
        from: &std::sync::Arc<Shadow>,
        src: usize,
        len: usize,
        between: &ID3D12Resource,
    ) {
        from.refresh(self, src as u64, len as u64);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        self.before_gpu_work();
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            wait_before_copy_read(host, &self.list, self.list7(), self.is_compute());
            self.list.ResourceBarrier(&[transition(
                between,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            self.list.CopyBufferRegion(between, 0, &from.buffer, from.offset(src as u64), len as u64);
            self.list.ResourceBarrier(&[transition(
                between,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            wait_after_copy_read(host, &self.list, self.list7(), self.is_compute());
        }
    }

    /// For a copy of `[src, src + len)` into a texture: uses the list's pooled
    /// intermediate buffer (`place_between`) to snapshot what shaders wrote
    /// there, at this place of the list. The caller MUST call
    /// [`Self::finish_place_source`] right after reading the returned buffer
    /// (and before any other `place_copy` / `place_source_pooled` call).
    pub(crate) fn place_source_pooled(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let host = host()?;
        let from = shaders_own(src, len)?;
        let between = self.place_between(len as u64)?;
        self.record_place_source(host, &from, src, len, &between);
        Some(between)
    }

    /// Returns the pooled buffer handed out by [`Self::place_source_pooled`]
    /// from `COPY_SOURCE` back to `COMMON` once its copy read has been recorded.
    pub(crate) fn finish_place_source(&self, between: &ID3D12Resource) {
        // SAFETY: an open list; `between` was left in `COPY_SOURCE` by `place_source_pooled`.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                between,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// Standalone snapshot buffer variant for callers/tests that hold the
    /// returned buffer independently without releasing it back to `COMMON`.
    #[cfg(test)]
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let host = host()?;
        let from = shaders_own(src, len)?;
        let buffer = host.uav_buffer((len as u64).next_multiple_of(1 << 16))?;
        name(&buffer, || "bytes between copies".into());
        self.keep(&buffer);
        self.record_place_source(host, &from, src, len, &buffer);
        Some(buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn place_barriers_close_cleanly() {
        let Some(host) = super::host() else {
            return;
        };
        let _ = host.log_messages();
        let cases: [(
            &str,
            unsafe fn(&Host, &ID3D12GraphicsCommandList, Option<&ID3D12GraphicsCommandList7>, bool),
        ); 4] = [
            ("wait_before_copy", wait_before_copy),
            ("wait_before_copy_read", wait_before_copy_read),
            ("wait_after_copy_write", wait_after_copy_write),
            ("wait_after_copy_read", wait_after_copy_read),
        ];
        let kinds = [
            (D3D12_COMMAND_LIST_TYPE_DIRECT, false, "direct"),
            (D3D12_COMMAND_LIST_TYPE_COMPUTE, true, "compute"),
        ];
        for (kind, is_compute, label) in kinds {
            for (name, f) in cases {
                let alloc: ID3D12CommandAllocator = unsafe {
                    host.device.CreateCommandAllocator(kind).unwrap()
                };
                let list: ID3D12GraphicsCommandList = unsafe {
                    host.device.CreateCommandList(0, kind, &alloc, None).unwrap()
                };
                let list7 = list.cast::<ID3D12GraphicsCommandList7>().ok();
                unsafe { f(host, &list, list7.as_ref(), is_compute) };
                unsafe { f(host, &list, None, is_compute) };
                let res = unsafe { list.Close() };
                let msgs = host.log_messages();
                assert!(res.is_ok(), "{name} ({label}) failed Close(): {res:?} debug={msgs:?}");
                assert_eq!(msgs, None, "{name} ({label}) triggered D3D12 debug layer error");
            }
        }
    }

    /// What copies with two sides cost to make (ignored: a measurement for
    /// `PORTSIDE_CARD_ALL`): buffers of 64 KiB on the card and in the PC's
    /// memory.
    #[test]
    #[ignore]
    fn small_buffers_cost() {
        let Some(host) = super::host() else {
            return;
        };
        const N: usize = 1000;
        let used = || host.video_memory().map_or(0, |m| m[1] >> 20);
        let before = used();
        let t = std::time::Instant::now();
        let card: Vec<_> = (0..N).map(|_| host.uav_buffer(1 << 16)).collect();
        let card_us = t.elapsed().as_micros() as f64 / N as f64;
        let after = used();
        let t = std::time::Instant::now();
        let pc: Vec<_> = (0..N).map(|_| host.shared_buffer(1 << 16)).collect();
        let pc_us = t.elapsed().as_micros() as f64 / N as f64;
        println!(
            "{N} buffers of 64 KiB: on the card {card_us:.0} us each, {} MB of its memory; in the PC's memory {pc_us:.0} us each",
            after.saturating_sub(before)
        );
        drop((card, pc));
    }
}
