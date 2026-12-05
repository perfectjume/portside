//! A DXIL vertex, pixel, compute or mesh shader under construction: the module,
//! the `dx.op` declarations it calls, its signatures and bound resources,
//! and the metadata and container that wrap it up (SM 6.6, validator 1.6).

use std::collections::HashMap;

use super::bitcode::{Attr, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};

/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads buffers through descriptors it picks from the view heap at an
/// index it computes (SM 6.6 dynamic resources): a raw buffer of
/// [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the bytes per
/// element of the buffer view at heap slot `i` (0: none or not a buffer).
/// The console's descriptor holds that stride and its hardware multiplies
/// the element index by it; the program's code does not say it, and the
/// used-resource list only names what tables hold. A shader that has this
/// root SRV also tells the host that the buffer views of the whole heap
/// must be ready when it runs, not only those its tables name.
pub const SLOT_STRIDES: u8 = 255;
/// The same table of strides and format kinds as [`SLOT_STRIDES`], bound for
/// shaders that only inspect views from descriptor tables (`RootType::Table`).
/// Kept distinct from [`SLOT_STRIDES`] so the host binds the table without
/// running the full bindless heap buffer sweep.
pub const SLOT_TABLE_STRIDES: u8 = 252;
/// The bits of a [`SLOT_STRIDES`] dword that hold the stride.
pub const VIEW_STRIDE_BITS: u32 = (1 << 30) - 1;
/// In a [`SLOT_STRIDES`] dword: a typed buffer view of an integer format
/// (`UINT` or `SINT`), whose 16-bit typed accesses (`_d16`) pass bits.
/// (After Portside 4243a96a.)
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed (`SINT`) format.
pub const VIEW_SIGNED: u32 = 1 << 30;
/// Dwords of the [`SLOT_STRIDES`] buffer: heap indices are clamped to it.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host keeps copies of the title
/// memory shaders use; a shader with such an access finds the copy by the
/// address:
///
/// - the root SRV `t<SLOT_MEMORY>` in [`ROOT_CBV_SPACE`] is a directory of
///   [`MEMORY_PAGES`] entries of two dwords, one per 64 KiB of title
///   address space: the number of the host copy holding that page (0: none
///   yet; with [`MEMORY_READ_ONLY`]: stores there are dropped) and the page's
///   byte offset in that copy;
/// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base`
///   the user-data dword of kind [`USER_MEMORY_BASE`]; slot `base` itself
///   reads zeros and drops writes;
/// - the root UAV `u<SLOT_FAULTS>` takes the page numbers of accesses that
///   found no copy ([`MEMORY_FAULTS`] dwords, dword 0 a sink), which the
///   host reads afterwards to make those copies for the frames to come.
pub const SLOT_MEMORY: u8 = 254;
/// See [`SLOT_MEMORY`].
pub const SLOT_FAULTS: u8 = 253;
/// Entries of the [`SLOT_MEMORY`] directory: title addresses below 128 GiB.
pub const MEMORY_PAGES: u32 = 1 << 21;
/// In a directory entry's first dword: shaders do not store there by address
/// (a title buffer the structure builder has not been given to write).
pub const MEMORY_READ_ONLY: u32 = 1 << 31;
/// Dwords of the [`SLOT_FAULTS`] buffer.
pub const MEMORY_FAULTS: u32 = 4096;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the memory copies' views ([`SLOT_MEMORY`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address in the root view of root parameter `slot`;
/// [`USER_ROOT_ADDRESS`] + 1: its bits from 32 up. Programs with a spilled
/// user-data table (the ray-tracing structure builder's) reach what their
/// root views name as title memory by address ([`SLOT_MEMORY`]): a root view
/// has no size, and the host's copy of what it names may end in the middle of
/// it (a structure of megabytes crosses the 4 MiB windows).
pub const USER_ROOT_ADDRESS: u32 = 0x104;
/// `RootType::Other` code of a user-data dword the host sets at a dispatch
/// counted in threads (the console's `DispatchX`): how many of the threads
/// numbered along X run (0: all of every group). The metadata's `dword` is
/// the group's width. Asked for by the structure builder's programs
/// ([`crate::spill::is_spilled`]).
pub const USER_DISPATCH_THREADS_X: u32 = 0x106;
/// `RootType::Other` code of a user-data dword the host computes: the CBV/SRV/UAV
/// view-heap slot index of the bounded raw buffer SRV backing the title's root SRV
/// at root parameter `slot` (`ResourceDescriptorHeap[idx]`).
pub const USER_ROOT_SRV: u32 = 0x107;
/// `RootType::Other` code of a user-data dword the host computes: the CBV/SRV/UAV
/// view-heap slot index of the bounded raw buffer UAV backing the title's root UAV
/// at root parameter `slot` (`ResourceDescriptorHeap[idx]`).
pub const USER_ROOT_UAV: u32 = 0x108;
/// `RootType::Other` code of a user-data dword the host computes: the
/// CBV/SRV/UAV view-heap index of the first constant buffer of the descriptor
/// table of root parameter `slot`; `dword` holds that buffer's slot in the
/// table (32 bytes each) in bits 0-15 and the slots from it up to the last
/// constant buffer (`span`) from bit 16. The code reads the table's
/// constant buffer at slot `k` at that index plus `k` minus the first's, so
/// that the host can make the constant buffers apart from the table's other
/// views (which stay in the title's own slots): the title writes a draw's
/// constants anew, and they alone need views of their own (5 Dec: about 80
/// thousand of the 410 thousand slots a frame made afresh for whole tables
/// were constant buffers). Not given, the host makes the table afresh whole
/// and the dword is (the table's base >> 5) plus the first's slot. A table
/// of which the code reads a constant buffer at an offset it computes is
/// listed in `HostShader::table_cbv_computed` (made afresh whole).
pub const USER_TABLE_CBV: u32 = 0x109;

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    /// ForceEarlyDepthStencil: HLSL's `[earlydepthstencil]` (no `SFI0` bit).
    pub const EARLY_DEPTH_STENCIL: u64 = 1 << 3;
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const DOUBLES: u64 = 1 << 2;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    /// Unordered views in a vertex, geometry or mesh program.
    pub const UAVS_EVERY_STAGE: u64 = 1 << 16;
    pub const ROVS: u64 = 1 << 18;
    pub const WAVE_OPS: u64 = 1 << 19;
    pub const BARYCENTRICS: u64 = 1 << 22;
    pub const INT64: u64 = 1 << 20;
    pub const ATOMIC_TYPED64: u64 = 1 << 27;
    pub const ATOMIC_HEAP64: u64 = 1 << 32;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
}

pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a geometry shader declares: triangles in, triangle strips out on
/// stream 0, one instance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub max_vertices: u32,
}

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a retail game's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
thread_local! {
    /// For a test's thread alone.
    pub(crate) static VIEW_LIMIT_HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    #[cfg(test)]
    if let Some(limit) = VIEW_LIMIT_HERE.get() {
        return limit;
    }
    VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Where the host's raw twins of its buffer views start in its view heaps (0: there are none).
///
/// A buffer a shader picks from the heap by an index it computes is read as raw bytes whatever
/// view the title has there, and the index comes from data: a record of a mesh long gone, a list
/// entry nothing wrote. On AMD a raw load through a view that is not raw (typed, structured, a
/// constant buffer's) has no end: it reads whatever lies there, up to 4 GiB on, and loses the
/// device where nothing does; and a texture's descriptor read as a buffer's is a wild address.
/// So the host keeps, for slot `i`, a raw `R32_TYPELESS` SRV of the same bytes at this place + `i`
/// (for buffer SRVs/UAVs and constant buffers alike, and a null raw view of everything else), and
/// shaders translated while this is set read picked buffers and constant buffers there, and tables'
/// buffers that they read as raw bytes.
/// A power of two above every slot index.
static RAW_VIEWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
thread_local! {
    /// For a test's thread alone.
    pub(crate) static RAW_VIEWS_HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// See [`RAW_VIEWS`].
pub fn set_raw_views(first: u32) {
    debug_assert!(first == 0 || first.is_power_of_two());
    RAW_VIEWS.store(first, std::sync::atomic::Ordering::Relaxed);
}

/// See [`RAW_VIEWS`]: where shaders translated now read the buffers they pick (0: in place).
pub fn raw_views() -> u32 {
    #[cfg(test)]
    if let Some(first) = RAW_VIEWS_HERE.get() {
        return first;
    }
    RAW_VIEWS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) struct Shader {
    pub m: Module,
    pub t: Types,
    pub pixel: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader's per-primitive outputs.
    pub prims: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// A geometry shader (the rectangle stage, `rect.rs`); `pixel` is false.
    pub geometry: Option<Geometry>,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// Root CBVs read, by root parameter index, with their handles.
    pub root_cbvs: Vec<(u8, V)>,
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    /// Root UAVs (raw buffers) read or written, likewise.
    pub root_uavs: Vec<(u8, V)>,
    pub flags: u64,
    /// Whether the shader picks descriptors dynamically from the title's
    /// resource heap (`RootType::ResourceHeap`), even when `SLOT_STRIDES` is
    /// elided (propagated to `HostShader::uses_resource_heap` so the host still
    /// runs the bindless buffer heap sweep).
    pub(crate) uses_resource_heap: bool,
    /// Root parameters of tables of which the code reads a constant buffer
    /// at an offset it computes (`HostShader::table_cbv_computed`).
    pub(crate) table_cbv_computed: Vec<u8>,
    /// Heap handles made with a non-uniform index.
    pub nonuniform_handles: u32,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    /// Of those, the program's own (the first ones; ours follow).
    pub title_lds_dwords: u32,
    lds: Option<V>,
    /// Already-emitted heap index clamps `(block, index, cap) -> clamped_v`,
    /// reused across calls in the entry block or the same basic block.
    clamps: HashMap<(usize, V, u32), V>,
    main: V,
    pub entry: usize,
}

impl Shader {
    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let main = m.function("main", main_ty, None, true);
        let entry = m.new_block();
        Shader {
            m,
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh: None,
            geometry: None,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            flags: 0,
            uses_resource_heap: false,
            table_cbv_computed: Vec::new(),
            nonuniform_handles: 0,
            threads: None,
            wave_size: None,
            lds_dwords: 0,
            title_lds_dwords: 0,
            lds: None,
            clamps: HashMap::new(),
            main,
            entry,
        }
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        if let Some(g) = self.lds {
            return g;
        }
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        let g = self.m.global("lds", arr, 3);
        self.lds = Some(g);
        g
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let mut params = vec![self.t.i32];
        params.extend(args.iter().map(|&a| self.m.type_of(a)));
        let fty = self.m.func_ty(ret, params);
        self.m.ptr(fty);
        let f = self
            .m
            .function(&format!("dx.op.{name}"), fty, Some(attr), false);
        let mut all = vec![self.m.i32(opcode)];
        all.extend(args);
        self.m.call(block, f, all)
    }

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let bind = [
            self.m.i32(0),
            self.m.i32(0),
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let (i, f) = (self.m.i32(0), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the root CBV of root parameter `slot`, made in the
    /// entry block.
    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 13, 65536);
        self.root_cbvs.push((slot, h));
        h
    }

    /// The handle of the root SRV (a raw buffer) of root parameter `slot`.
    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of the root UAV (a raw buffer) of root parameter `slot`:
    /// `u<slot>` in [`ROOT_CBV_SPACE`].
    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, h));
        h
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set).
    pub fn sampler_handle(&mut self, block: usize, n: u32) -> V {
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if self.cmp_samplers >> n & 1 != 0 {
            0x8000
        } else {
            0
        };
        self.annotate(block, h, 14 | cmp, 0)
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
        )
    }

    /// A descriptor heap handle, annotated with `props`; `nonuniform` when
    /// the index may differ between lanes (`NonUniformResourceIndex`).
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        self.heap_handle_at(block, index, sampler, nonuniform, props, false)
    }

    /// [`Shader::heap_handle`]; `bounded`: the index is inside the host's heap already
    /// ([`raw_views`]).
    pub fn heap_handle_at(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
        bounded: bool,
    ) -> V {
        // A view index past the host heap (`set_view_heap_limit`) reads its null slot instead
        // (the raw twins of buffer views lie past it: such an index comes bounded).
        // A sampler heap has at most 2,048 samplers on any host: an index past that (a number
        // read from memory the host has not got yet) stays inside the largest heap there is.
        // shortcut: not the bound heap's own count, which a title heap smaller than 2,048
        // would need.
        let cap = if sampler {
            2047
        } else if bounded {
            0
        } else {
            view_heap_limit()
        };
        // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
        let index = if cap != 0 {
            if let Some(c) = self.m.const_u32_of(index, 8) {
                self.m.i32(c.min(cap))
            } else if self
                .m
                .known_max_u32_with(index, self.threads, None, 8)
                .is_some_and(|max| max <= cap)
            {
                index
            } else if let Some(&cached) = self
                .clamps
                .get(&(self.entry, index, cap))
                .or_else(|| self.clamps.get(&(block, index, cap)))
            {
                cached
            } else {
                let lim = self.m.i32(cap);
                let i32t = self.t.i32;
                let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, lim]);
                self.m.tag(v, super::bitcode::Tag::Clamp);
                self.clamps.insert((block, index, cap), v);
                v
            }
        } else {
            index
        };
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        self.nonuniform_handles += u32::from(nonuniform);
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        self.annotate(block, h, props.0, props.1)
    }

    /// The finished container.
    pub fn finish(mut self) -> Vec<u8> {
        if self.pixel {
            // Reading a per-vertex value with attributeAtVertex needs a
            // constant input, even when the source declaration was smooth.
            // D3D requires all components packed into the same register to
            // share a mode, including the ones the shader never reads.
            for index in 0..self.inputs.len() {
                let unused = &self.inputs[index];
                if unused.kind != 0 || unused.usage != 0 || unused.row.is_none() {
                    continue;
                }
                let mut modes = self.inputs.iter()
                    .filter(|e| e.row == unused.row && e.usage != 0)
                    .map(|e| e.interp);
                if let Some(mode) = modes.next()
                    && (mode == 1 || unused.comp == 9)
                    && modes.all(|other| other == mode)
                {
                    self.inputs[index].interp = mode;
                }
            }
        }
        let ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        // The clean-up, before anything is declared about the code: a
        // feature whose last use it removed (or that was never actually
        // emitted into reachable code, e.g. `WAVE_OPS` when only native
        // `dx.op.deriv*` survives) must not be declared (the validator
        // compares the flags with what the code uses).
        let passes = super::shader_opt() & super::bitcode::opt::MODULE;
        self.m.threads = self.threads;
        if passes != 0 {
            self.m.optimise(passes);
        }
        let used = self.m.usage();
        for (flag, used) in [
            (flags::ROVS, used.rovs),
            (flags::WAVE_OPS, used.wave_ops),
            (flags::INT64, used.int64),
            (flags::TYPED_UAV_LOADS, used.typed_uav_loads),
            (flags::RESOURCE_HEAP, used.heap_views),
            (flags::SAMPLER_HEAP, used.heap_samplers),
            (flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64, used.atomic64),
        ] {
            if !used {
                self.flags &= !flag;
            }
        }
        // Unordered views outside pixel and compute programs (memory by
        // address), as DXC counts them: ranges declared below, not views
        // picked from the heap (Portside a1a2077a).
        let compute = self.threads.is_some() && self.mesh.is_none() && self.geometry.is_none();
        if !self.root_uavs.is_empty() && !self.pixel && !compute {
            self.flags |= flags::UAVS_EVERY_STAGE;
        }
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || !self.root_cbvs.is_empty()
            || !self.root_srvs.is_empty()
            || !self.root_uavs.is_empty()
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, 0)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: 0,
                    dxil_kind: 13,
                });
            }
            let blob = self.m.array(16384, self.t.i32);
            let ty = self.m.named_struct("RootCbv", vec![blob]);
            let p = self.m.ptr(ty);
            let u = self.m.undef(p);
            for (slot, _) in self.root_cbvs.clone() {
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, ROOT_CBV_SPACE)),
                    Some(i32c(&mut self, u32::from(slot))),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, 65536)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: ROOT_CBV_SPACE,
                    register: u32::from(slot),
                    dxil_kind: 13,
                });
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            let mut srvs = None;
            if !self.root_srvs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_srvs.clone().into_iter().enumerate() {
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(i32c(&mut self, 0)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !self.root_uavs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_uavs.clone().into_iter().enumerate() {
                    // Id, variable, name, space, lower bound, range size,
                    // shape (11: raw buffer), globally coherent, counter,
                    // rasterizer ordered, no extra properties.
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(no),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 7,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, n)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them as the module does: CBVs, samplers, SRVs, UAVs.
            bindings.sort_by_key(|b| match b.kind {
                2 => 0,
                1 => 1,
                7 => 3,
                _ => 2,
            });
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        let mut view_deps: Option<(u32, u32, Vec<u32>)> = None;
        if graphics {
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count.
            if self.mesh.is_some() {
                view.push(scalars(&self.prims));
            }
            if ni > 0 && no > 0 {
                let deps = self.compute_view_id_deps(ni, no);
                view.extend_from_slice(&deps);
                view_deps = Some((ni, no, deps));
            }
            // A geometry shader lists four streams: the other three have
            // no outputs.
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(self.prims.clone());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
        if self.pixel && self.outputs.iter().any(|o| o.kind == 20) {
            self.flags |= flags::STENCIL_REF;
        }
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            props.push(self.m.md_value(f));
        }
        if let Some(g) = self.geometry {
            // Input primitive (3: triangles), maximum vertices, stream
            // mask, output topology (5: triangle strips), instances.
            props.push(i32c(&mut self, 1));
            let state = [3, g.max_vertices, 1, 5, 1].map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(threads) = self.threads {
            let t = threads.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        if let Some(n) = self.wave_size {
            props.push(i32c(&mut self, 11));
            let n = Some(i32c(&mut self, n));
            props.push(self.m.md_node(vec![n]));
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("portside");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        let version = self.m.md_node(vec![Some(one), Some(six)]);
        self.m.named_md("dx.version", vec![version]);
        self.m.named_md("dx.valver", vec![version]);
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(six)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);

        let bitcode = self.m.write();
        super::bitcode::census::note(&self.m, &bitcode);
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend((kind << 16 | 0x66).to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend(0x106u32.to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let mut features = 0u64;
        if self.flags & flags::DOUBLES != 0 {
            features |= 0x1;
        }
        if self.flags & flags::UAVS_EVERY_STAGE != 0 {
            features |= 0x4;
        }
        if self.flags & flags::STENCIL_REF != 0 {
            features |= 0x200;
        }
        if self.flags & flags::TYPED_UAV_LOADS != 0 {
            features |= 0x800;
        }
        if self.flags & flags::ROVS != 0 {
            features |= 0x1000;
        }
        if self.flags & flags::WAVE_OPS != 0 {
            features |= 0x4000;
        }
        if self.flags & flags::INT64 != 0 {
            features |= 0x8000;
        }
        if self.flags & flags::BARYCENTRICS != 0 {
            features |= 0x2_0000;
        }
        if self.flags & flags::RESOURCE_HEAP != 0 {
            features |= 0x200_0000;
        }
        if self.flags & flags::SAMPLER_HEAP != 0 {
            features |= 0x400_0000;
        }
        if self.flags & flags::ATOMIC_TYPED64 != 0 {
            features |= 0x40_0000;
        }
        if self.flags & flags::ATOMIC_HEAP64 != 0 {
            features |= 0x1000_0000;
        }
        let sfi0 = features.to_le_bytes();
        let isg1 = container::signature(&self.inputs, true);
        let osg1 = container::signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let mut psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: self.mesh.map(|m| (m, self.lds_dwords * 4)),
            geometry: self.geometry.map(|g| g.max_vertices),
            bindings: &bindings,
            threads: self.threads.unwrap_or_default(),
            wave_size: self.wave_size,
        });
        if let Some((ni, no, ref deps)) = view_deps {
            patch_psv_view_deps(&mut psv0, &self.inputs, &self.outputs, ni, no, deps);
        }
        let hash = [0u8; 20];
        let psg1 = container::signature(&self.prims, false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        container::build(&parts)
    }

    /// The user-data buffer's annotation carries its size, known only now.
    fn fix_user_data_size(&mut self, size: u32) {
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        let new = self.m.aggregate(self.t.props, &new);
        self.m.replace_const(old, new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
    }

    /// Computes exact per-input-component to per-output-component dependency
    /// bitmasks (`ni * no.div_ceil(32)` `u32` words) over the post-optimisation
    /// module, accounting for SSA dataflow, control dependence (including Phi
    /// incoming blocks and `dx.op.discard` / GS stream ops), and mutable memory.
    fn compute_view_id_deps(&self, ni: u32, no: u32) -> Vec<u32> {
        let bitcode = self.m.write();
        let Some(dec) = decode_bitcode(&bitcode) else {
            debug_assert!(false, "failed to decode emitted bitcode for dx.viewIdState");
            return all_ones_view_deps(ni, no);
        };
        compute_deps_from_decoded(&dec, &self.inputs, &self.outputs, ni, no)
    }
}

/// Conservative fallback (`dx.viewIdState` all-ones matrix).
fn all_ones_view_deps(ni: u32, no: u32) -> Vec<u32> {
    let out_words = no.div_ceil(32);
    let mut deps = Vec::with_capacity((ni * out_words) as usize);
    for _ in 0..ni {
        for k in 0..out_words {
            let bits = (no - 32 * k).min(32);
            deps.push(if bits == 32 {
                u32::MAX
            } else {
                (1u32 << bits) - 1
            });
        }
    }
    deps
}

/// Overwrites the trailing `InputToOutputTable` written by [`container::psv`]
/// so `PSV0` matches `dx.viewIdState` word-for-word (required by `dxil.dll`).
fn patch_psv_view_deps(
    psv0: &mut [u8],
    inputs: &[SigElement],
    outputs: &[SigElement],
    ni: u32,
    no: u32,
    deps: &[u32],
) {
    let vectors = |els: &[SigElement]| {
        els.iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0)
    };
    let (in_vectors, out_vectors) = (vectors(inputs), vectors(outputs));
    if in_vectors == 0 || out_vectors == 0 {
        return;
    }
    let per = no.div_ceil(32) as usize;
    let psv_per = (out_vectors * 4).div_ceil(32) as usize;
    let rows = (in_vectors * 4) as usize;
    let tail_bytes = rows * psv_per * 4;
    debug_assert!(psv0.len() >= tail_bytes);
    if psv0.len() < tail_bytes {
        return;
    }
    let mut off = psv0.len() - tail_bytes;
    for i in 0..rows {
        for k in 0..psv_per {
            let expected_old = if (i as u32) < ni {
                let bits = no.saturating_sub(32 * k as u32).min(32);
                if bits == 32 {
                    u32::MAX
                } else {
                    (1u32 << bits) - 1
                }
            } else {
                0
            };
            let cur = u32::from_le_bytes([psv0[off], psv0[off + 1], psv0[off + 2], psv0[off + 3]]);
            debug_assert_eq!(cur, expected_old, "PSV0 tail mismatch at row {i}, word {k}");
            let word = if (i as u32) < ni && k < per {
                deps[i * per + k]
            } else {
                0
            };
            psv0[off..off + 4].copy_from_slice(&word.to_le_bytes());
            off += 4;
        }
    }
}

/// Decoded post-optimisation bitcode view for exact `dx.viewIdState` analysis.
struct DecodedModule {
    /// For global `g` (`val_id == g`), whether it is an immutable constant global.
    global_is_const: Vec<bool>,
    /// Value ID of the first constant (`num_globals + num_funcs`).
    const_base: u32,
    /// Integer value of each constant (`None` for undef/float/aggregate).
    const_ints: Vec<Option<i64>>,
    /// Value ID of the first non-void instruction (`const_base + const_ints.len()`).
    base: u32,
    /// Count of non-void instruction values (`val_id - base` in `0..num_vals`).
    num_vals: usize,
    /// Value-symbol-table names indexed by absolute value ID (globals then functions).
    names: Vec<String>,
    /// Underlying pointer operand for `Gep` / `Bitcast` instructions (`val_id - base`),
    /// used to distinguish immutable constant-table loads from mutable `@lds` loads.
    ptr_base: Vec<Option<u32>>,
    blocks: Vec<DecBlock>,
}

impl DecodedModule {
    fn const_u32(&self, v: u32) -> Option<u32> {
        let idx = v.checked_sub(self.const_base)? as usize;
        let val = self.const_ints.get(idx).copied().flatten()?;
        u32::try_from(val).ok()
    }

    fn dx_op(&self, fn_val: u32) -> &str {
        self.names
            .get(fn_val as usize)
            .and_then(|n| n.strip_prefix("dx.op."))
            .unwrap_or("")
    }

    fn is_const_global_ptr(&self, mut v: u32) -> bool {
        for _ in 0..16 {
            if (v as usize) < self.global_is_const.len() {
                return self.global_is_const[v as usize];
            }
            let Some(idx) = v.checked_sub(self.base).map(|x| x as usize) else {
                return false;
            };
            match self.ptr_base.get(idx).copied().flatten() {
                Some(parent) => v = parent,
                None => return false,
            }
        }
        false
    }
}

#[derive(Default)]
struct DecBlock {
    insts: Vec<DecInst>,
    term: DecTerm,
}

#[derive(Clone, Copy, Default)]
enum DecTerm {
    #[default]
    Ret,
    Br(usize),
    CondBr(u32, usize, usize),
}

enum DecInst {
    Op3 {
        dst: usize,
        ops: [u32; 3],
        len: u8,
    },
    Phi {
        dst: usize,
        incoming: Vec<(u32, usize)>,
    },
    Gep {
        dst: usize,
        ops: Vec<u32>,
    },
    Load {
        dst: usize,
        ptr: u32,
    },
    Store {
        ptr: u32,
        val: u32,
    },
    MemRmw {
        dst: usize,
        ops: [u32; 3],
        len: u8,
    },
    Call {
        dst: Option<usize>,
        fn_val: u32,
        args: Vec<u32>,
    },
}

struct BitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() < 4 || &bytes[..4] != b"BC\xC0\xDE" {
            return None;
        }
        Some(Self { bytes, bit_pos: 32 })
    }

    fn read(&mut self, width: u32) -> Option<u64> {
        let w = width as usize;
        if self.bit_pos.checked_add(w)? > self.bytes.len() * 8 {
            return None;
        }
        let mut out = 0u64;
        let mut filled = 0usize;
        while filled < w {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let take = (8 - bit_off).min(w - filled);
            let mask = (1u16 << take) - 1;
            let bits = (u16::from(self.bytes[byte_idx]) >> bit_off) & mask;
            out |= u64::from(bits) << filled;
            self.bit_pos += take;
            filled += take;
        }
        Some(out)
    }

    fn align_32(&mut self) {
        self.bit_pos = (self.bit_pos + 31) & !31;
    }

    fn vbr(&mut self, width: u32) -> Option<u64> {
        let step = width.checked_sub(1)?;
        let hi = 1u64 << step;
        let mask = hi - 1;
        let mut out = 0u64;
        let mut shift = 0u32;
        loop {
            let piece = self.read(width)?;
            if shift < 64 {
                out |= (piece & mask) << shift;
            }
            if piece < hi {
                return Some(out);
            }
            shift = shift.saturating_add(step);
            if shift > 70 {
                return None;
            }
        }
    }

    fn enter_subblock(&mut self) -> Option<(u64, u32, usize)> {
        let id = self.vbr(8)?;
        let width = u32::try_from(self.vbr(4)?).ok()?;
        if width == 0 || width > 32 {
            return None;
        }
        self.align_32();
        let len_words = usize::try_from(self.read(32)?).ok()?;
        let end_bit = self.bit_pos.checked_add(len_words.checked_mul(32)?)?;
        if end_bit > self.bytes.len() * 8 {
            return None;
        }
        Some((id, width, end_bit))
    }

    fn read_record(&mut self, ops: &mut Vec<u64>) -> Option<u64> {
        let code = self.vbr(6)?;
        let n = usize::try_from(self.vbr(6)?).ok()?;
        ops.clear();
        ops.reserve(n);
        for _ in 0..n {
            ops.push(self.vbr(6)?);
        }
        Some(code)
    }
}

fn decode_signed(u: u64) -> i64 {
    if u & 1 == 0 {
        (u >> 1) as i64
    } else {
        (u >> 1).wrapping_neg() as i64
    }
}

fn abs_rel(inst_id: u32, rel: u64) -> Option<u32> {
    let r = u32::try_from(rel).ok()?;
    inst_id.checked_sub(r)
}

/// Decodes the unabbreviated LLVM 3.7 bitcode emitted by `bitcode::Module::write`.
fn decode_bitcode(bytes: &[u8]) -> Option<DecodedModule> {
    const MODULE_BLOCK: u64 = 8;
    const CONSTANTS_BLOCK: u64 = 11;
    const FUNCTION_BLOCK: u64 = 12;
    const VALUE_SYMTAB_BLOCK: u64 = 14;
    const TYPE_BLOCK: u64 = 17;

    let mut r = BitReader::new(bytes)?;
    if r.read(2)? != 1 {
        return None;
    }
    let (top_id, mod_width, _mod_end) = r.enter_subblock()?;
    if top_id != MODULE_BLOCK {
        return None;
    }

    let mut type_is_void: Vec<bool> = Vec::new();
    let mut func_ret_ty: Vec<Option<usize>> = Vec::new();
    let mut global_is_const: Vec<bool> = Vec::new();
    let mut num_funcs = 0usize;
    let mut const_ints: Vec<Option<i64>> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut ptr_base: Vec<Option<u32>> = Vec::new();
    let mut blocks: Vec<DecBlock> = Vec::new();
    let mut const_base = 0u32;
    let mut base = 0u32;
    let mut num_vals = 0usize;
    let mut saw_function = false;
    let mut ops: Vec<u64> = Vec::new();

    loop {
        match r.read(mod_width)? {
            0 => {
                r.align_32();
                break;
            }
            3 => {
                let code = r.read_record(&mut ops)?;
                match code {
                    7 => global_is_const.push((*ops.get(1)? & 1) != 0),
                    8 => num_funcs += 1,
                    _ => {}
                }
            }
            1 => {
                let (sub_id, sub_width, sub_end) = r.enter_subblock()?;
                match sub_id {
                    TYPE_BLOCK => loop {
                        match r.read(sub_width)? {
                            0 => {
                                r.align_32();
                                break;
                            }
                            3 => match r.read_record(&mut ops)? {
                                1 | 19 => {}
                                2 => {
                                    type_is_void.push(true);
                                    func_ret_ty.push(None);
                                }
                                21 => {
                                    type_is_void.push(false);
                                    func_ret_ty.push(Some(usize::try_from(*ops.get(1)?).ok()?));
                                }
                                3 | 4 | 7 | 8 | 11 | 18 | 20 => {
                                    type_is_void.push(false);
                                    func_ret_ty.push(None);
                                }
                                _ => return None,
                            },
                            _ => return None,
                        }
                    },
                    CONSTANTS_BLOCK => loop {
                        match r.read(sub_width)? {
                            0 => {
                                r.align_32();
                                break;
                            }
                            3 => match r.read_record(&mut ops)? {
                                1 => {}
                                4 => const_ints.push(Some(decode_signed(*ops.first()?))),
                                3 | 6 | 7 => const_ints.push(None),
                                _ => return None,
                            },
                            _ => return None,
                        }
                    },
                    VALUE_SYMTAB_BLOCK => loop {
                        match r.read(sub_width)? {
                            0 => {
                                r.align_32();
                                break;
                            }
                            3 => {
                                if r.read_record(&mut ops)? == 1 {
                                    let vid = usize::try_from(*ops.first()?).ok()?;
                                    let raw: Vec<u8> = ops[1..].iter().map(|&c| c as u8).collect();
                                    let name = String::from_utf8(raw).ok()?;
                                    if names.len() <= vid {
                                        names.resize_with(vid + 1, String::new);
                                    }
                                    names[vid] = name;
                                }
                            }
                            _ => return None,
                        }
                    },
                    FUNCTION_BLOCK => {
                        const_base = u32::try_from(global_is_const.len() + num_funcs).ok()?;
                        base = const_base.checked_add(u32::try_from(const_ints.len()).ok()?)?;
                        let mut inst_id = base;
                        let mut cur_blk = 0usize;
                        loop {
                            match r.read(sub_width)? {
                                0 => {
                                    r.align_32();
                                    break;
                                }
                                3 => match r.read_record(&mut ops)? {
                                    1 => {
                                        let nb = usize::try_from(*ops.first()?).ok()?;
                                        blocks = (0..nb).map(|_| DecBlock::default()).collect();
                                    }
                                    2 | 28 => {
                                        let a = abs_rel(inst_id, *ops.first()?)?;
                                        let b = abs_rel(inst_id, *ops.get(1)?)?;
                                        let dst = (inst_id - base) as usize;
                                        blocks.get_mut(cur_blk)?.insts.push(DecInst::Op3 {
                                            dst,
                                            ops: [a, b, 0],
                                            len: 2,
                                        });
                                        ptr_base.push(None);
                                        inst_id += 1;
                                    }
                                    3 => {
                                        let v = abs_rel(inst_id, *ops.first()?)?;
                                        let cast_op = *ops.get(2)?;
                                        let dst = (inst_id - base) as usize;
                                        blocks.get_mut(cur_blk)?.insts.push(DecInst::Op3 {
                                            dst,
                                            ops: [v, 0, 0],
                                            len: 1,
                                        });
                                        ptr_base.push((cast_op == 11).then_some(v));
                                        inst_id += 1;
                                    }
                                    26 => {
                                        let a = abs_rel(inst_id, *ops.first()?)?;
                                        let dst = (inst_id - base) as usize;
                                        blocks.get_mut(cur_blk)?.insts.push(DecInst::Op3 {
                                            dst,
                                            ops: [a, 0, 0],
                                            len: 1,
                                        });
                                        ptr_base.push(None);
                                        inst_id += 1;
                                    }
                                    29 => {
                                        let t = abs_rel(inst_id, *ops.first()?)?;
                                        let f = abs_rel(inst_id, *ops.get(1)?)?;
                                        let c = abs_rel(inst_id, *ops.get(2)?)?;
                                        let dst = (inst_id - base) as usize;
                                        blocks.get_mut(cur_blk)?.insts.push(DecInst::Op3 {
                                            dst,
                                            ops: [t, f, c],
                                            len: 3,
                                        });
                                        ptr_base.push(None);
                                        inst_id += 1;
                                    }
                                    16 => {
                                        if ops.is_empty() || !(ops.len() - 1).is_multiple_of(2) {
                                            return None;
                                        }
                                        let mut incoming = Vec::with_capacity((ops.len() - 1) / 2);
                                        for pair in ops[1..].chunks_exact(2) {
                                            let delta = decode_signed(pair[0]);
                                            let v = u32::try_from(
                                                i64::from(inst_id).checked_sub(delta)?,
                                            )
                                            .ok()?;
                                            let pred = usize::try_from(pair[1]).ok()?;
                                            incoming.push((v, pred));
                                        }
                                        let dst = (inst_id - base) as usize;
                                        blocks
                                            .get_mut(cur_blk)?
                                            .insts
                                            .push(DecInst::Phi { dst, incoming });
                                        ptr_base.push(None);
                                        inst_id += 1;
                                    }
                                    43 => {
                                        if ops.len() < 3 {
                                            return None;
                                        }
                                        let ptr = abs_rel(inst_id, ops[2])?;
                                        let mut gep_ops = Vec::with_capacity(ops.len() - 2);
                                        gep_ops.push(ptr);
                                        for &rel in &ops[3..] {
                                            gep_ops.push(abs_rel(inst_id, rel)?);
                                        }
                                        let dst = (inst_id - base) as usize;
                                        blocks.get_mut(cur_blk)?.insts.push(DecInst::Gep {
                                            dst,
                                            ops: gep_ops,
                                        });
                                        ptr_base.push(Some(ptr));
                                        inst_id += 1;
                                    }
                                    20 => {
                                        let ptr = abs_rel(inst_id, *ops.first()?)?;
                                        let dst = (inst_id - base) as usize;
                                        blocks
                                            .get_mut(cur_blk)?
                                            .insts
                                            .push(DecInst::Load { dst, ptr });
                                        ptr_base.push(None);
                                        inst_id += 1;
                                    }
                                    44 => {
                                        let ptr = abs_rel(inst_id, *ops.first()?)?;
                                        let val = abs_rel(inst_id, *ops.get(1)?)?;
                                        blocks
                                            .get_mut(cur_blk)?
                                            .insts
                                            .push(DecInst::Store { ptr, val });
                                    }
                                    38 => {
                                        let ptr = abs_rel(inst_id, *ops.first()?)?;
                                        let val = abs_rel(inst_id, *ops.get(1)?)?;
                                        let dst = (inst_id - base) as usize;
                                        blocks.get_mut(cur_blk)?.insts.push(DecInst::MemRmw {
                                            dst,
                                            ops: [ptr, val, 0],
                                            len: 2,
                                        });
                                        ptr_base.push(None);
                                        inst_id += 1;
                                    }
                                    46 => {
                                        let ptr = abs_rel(inst_id, *ops.first()?)?;
                                        let cmp = abs_rel(inst_id, *ops.get(1)?)?;
                                        let new = abs_rel(inst_id, *ops.get(2)?)?;
                                        let dst = (inst_id - base) as usize;
                                        blocks.get_mut(cur_blk)?.insts.push(DecInst::MemRmw {
                                            dst,
                                            ops: [ptr, cmp, new],
                                            len: 3,
                                        });
                                        ptr_base.push(None);
                                        inst_id += 1;
                                    }
                                    34 => {
                                        if ops.len() < 4 {
                                            return None;
                                        }
                                        let fty = usize::try_from(ops[2]).ok()?;
                                        let ret_ty = func_ret_ty.get(fty).copied().flatten()?;
                                        let is_void = *type_is_void.get(ret_ty)?;
                                        let fn_val = abs_rel(inst_id, ops[3])?;
                                        let mut args = Vec::with_capacity(ops.len() - 4);
                                        for &rel in &ops[4..] {
                                            args.push(abs_rel(inst_id, rel)?);
                                        }
                                        let dst = if is_void {
                                            None
                                        } else {
                                            let d = (inst_id - base) as usize;
                                            ptr_base.push(None);
                                            inst_id += 1;
                                            Some(d)
                                        };
                                        blocks.get_mut(cur_blk)?.insts.push(DecInst::Call {
                                            dst,
                                            fn_val,
                                            args,
                                        });
                                    }
                                    10 => {
                                        blocks.get_mut(cur_blk)?.term = DecTerm::Ret;
                                        cur_blk += 1;
                                    }
                                    11 => {
                                        let nb = blocks.len();
                                        let term = if ops.len() == 1 {
                                            let t = usize::try_from(ops[0]).ok()?;
                                            if t >= nb {
                                                return None;
                                            }
                                            DecTerm::Br(t)
                                        } else if ops.len() == 3 {
                                            let t = usize::try_from(ops[0]).ok()?;
                                            let f = usize::try_from(ops[1]).ok()?;
                                            if t >= nb || f >= nb {
                                                return None;
                                            }
                                            DecTerm::CondBr(abs_rel(inst_id, ops[2])?, t, f)
                                        } else {
                                            return None;
                                        };
                                        blocks.get_mut(cur_blk)?.term = term;
                                        cur_blk += 1;
                                    }
                                    _ => return None,
                                },
                                _ => return None,
                            }
                        }
                        if blocks.is_empty() || cur_blk != blocks.len() {
                            return None;
                        }
                        num_vals = (inst_id - base) as usize;
                        saw_function = true;
                    }
                    _ => r.bit_pos = sub_end,
                }
            }
            _ => return None,
        }
    }

    if !saw_function {
        return None;
    }
    Some(DecodedModule {
        global_is_const,
        const_base,
        const_ints,
        base,
        num_vals,
        names,
        ptr_base,
        blocks,
    })
}

/// Computes direct control-dependence predecessors (`cd_direct[b]`: branch
/// blocks whose `CondBr` directly controls whether block `b` executes) via
/// Cooper-Harvey-Kennedy post-dominators and the reverse dominance frontier.
/// Also returns `post_reached[b]` (whether `b` reaches `Ret`).
fn compute_control_deps(blocks: &[DecBlock]) -> (Vec<Vec<usize>>, Vec<bool>) {
    let n = blocks.len();
    let exit = n;
    let mut rev_succs = vec![Vec::new(); n + 1];
    for (b, blk) in blocks.iter().enumerate() {
        match blk.term {
            DecTerm::Ret => rev_succs[exit].push(b),
            DecTerm::Br(t) => rev_succs[t].push(b),
            DecTerm::CondBr(_, t, f) => {
                rev_succs[t].push(b);
                if f != t {
                    rev_succs[f].push(b);
                }
            }
        }
    }

    // Reverse postorder of the reverse CFG rooted at virtual `exit`.
    let mut seen = vec![false; n + 1];
    let mut post = Vec::with_capacity(n + 1);
    let mut stack = vec![(exit, 0usize)];
    seen[exit] = true;
    while let Some(top) = stack.last_mut() {
        let (u, k) = *top;
        top.1 += 1;
        match rev_succs[u].get(k) {
            Some(&v) if !seen[v] => {
                seen[v] = true;
                stack.push((v, 0));
            }
            Some(_) => {}
            None => {
                post.push(u);
                stack.pop();
            }
        }
    }
    post.reverse();
    let mut rpo = vec![usize::MAX; n + 1];
    for (idx, &u) in post.iter().enumerate() {
        rpo[u] = idx;
    }

    // Immediate post-dominators (Cooper, Harvey & Kennedy).
    let mut ipdom = vec![usize::MAX; n + 1];
    ipdom[exit] = exit;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &post[1..] {
            let mut new = usize::MAX;
            let mut merge_pred = |raw_p: usize| {
                // A branch arm that never reaches `Ret` (infinite loop) cannot
                // be post-dominated by the terminating arm; treat it as `exit`.
                let p = if rpo[raw_p] == usize::MAX {
                    exit
                } else {
                    raw_p
                };
                if ipdom[p] == usize::MAX {
                    return;
                }
                if new == usize::MAX {
                    new = p;
                    return;
                }
                let (mut x, mut y) = (p, new);
                while x != y {
                    while rpo[x] > rpo[y] {
                        x = ipdom[x];
                    }
                    while rpo[y] > rpo[x] {
                        y = ipdom[y];
                    }
                }
                new = x;
            };
            match blocks[b].term {
                DecTerm::Ret => merge_pred(exit),
                DecTerm::Br(t) => merge_pred(t),
                DecTerm::CondBr(_, t, f) => {
                    merge_pred(t);
                    if f != t {
                        merge_pred(f);
                    }
                }
            }
            if ipdom[b] != new {
                ipdom[b] = new;
                changed = true;
            }
        }
    }

    // Reverse dominance frontier: branch block `x` enters `cd_direct[y]` iff
    // `y` post-dominates a successor of `x` without strictly post-dominating `x`.
    let mut cd_direct = vec![Vec::new(); n];
    for (x, blk) in blocks.iter().enumerate() {
        if ipdom[x] == usize::MAX {
            continue;
        }
        if let DecTerm::CondBr(_, t, f) = blk.term
            && t != f
        {
            for s in [t, f] {
                if ipdom[s] == usize::MAX {
                    continue;
                }
                let mut runner = s;
                while runner != ipdom[x] && runner != exit {
                    if !cd_direct[runner].contains(&x) {
                        cd_direct[runner].push(x);
                    }
                    let next = ipdom[runner];
                    if next == runner || next == usize::MAX {
                        break;
                    }
                    runner = next;
                }
            }
        }
    }

    let post_reached = ipdom[..n].iter().map(|&p| p != usize::MAX).collect();
    (cd_direct, post_reached)
}

fn bitset_or(dst: &mut [u32], src: &[u32]) -> bool {
    let mut changed = false;
    for (d, &s) in dst.iter_mut().zip(src) {
        let next = *d | s;
        if next != *d {
            *d = next;
            changed = true;
        }
    }
    changed
}

fn or_within(buf: &mut [u32], stride: usize, dst: usize, src: usize) -> bool {
    if dst == src {
        return false;
    }
    let (d0, s0) = (dst * stride, src * stride);
    let mut changed = false;
    for k in 0..stride {
        let cur = buf[d0 + k];
        let next = cur | buf[s0 + k];
        if next != cur {
            buf[d0 + k] = next;
            changed = true;
        }
    }
    changed
}

fn or_val_into_val(
    val_in: &mut [u32],
    dst: usize,
    src_val: u32,
    base: u32,
    num_vals: usize,
    stride: usize,
) -> bool {
    let Some(src) = src_val.checked_sub(base).map(|x| x as usize) else {
        return false;
    };
    if src >= num_vals {
        return false;
    }
    or_within(val_in, stride, dst, src)
}

fn or_val_into_slice(
    dst: &mut [u32],
    src_val: u32,
    val_in: &[u32],
    base: u32,
    num_vals: usize,
    stride: usize,
) -> bool {
    let Some(src) = src_val.checked_sub(base).map(|x| x as usize) else {
        return false;
    };
    if src >= num_vals {
        return false;
    }
    bitset_or(dst, &val_in[src * stride..(src + 1) * stride])
}

fn set_bit_range(dst: &mut [u32], lo: u32, hi: u32) {
    for bit in lo..hi {
        dst[(bit / 32) as usize] |= 1u32 << (bit % 32);
    }
}

fn compute_deps_from_decoded(
    dec: &DecodedModule,
    inputs: &[SigElement],
    outputs: &[SigElement],
    ni: u32,
    no: u32,
) -> Vec<u32> {
    let n_blocks = dec.blocks.len();
    let num_vals = dec.num_vals;
    let in_words = ni.div_ceil(32) as usize;
    let (cd_direct, post_reached) = compute_control_deps(&dec.blocks);

    let mut val_in = vec![0u32; num_vals * in_words];
    let mut blk_cd = vec![0u32; n_blocks * in_words];
    let mut mem_in = vec![0u32; in_words];

    // Seed input loads (`loadInput`, `attributeAtVertex`, `eval*`).
    for blk in &dec.blocks {
        for inst in &blk.insts {
            if let DecInst::Call {
                dst: Some(dst),
                fn_val,
                args,
            } = inst
                && args.len() >= 4
            {
                let op_name = dec.dx_op(*fn_val);
                let is_input_load = op_name.starts_with("loadInput.")
                    || op_name.starts_with("attributeAtVertex.")
                    || op_name.starts_with("evalSnapped.")
                    || op_name.starts_with("evalSampleIndex.")
                    || op_name.starts_with("evalCentroid.");
                if !is_input_load {
                    continue;
                }
                let row_slice = &mut val_in[*dst * in_words..(*dst + 1) * in_words];
                match dec.const_u32(args[1]).and_then(|id| inputs.get(id as usize)) {
                    Some(el) => {
                        if let Some(start_row) = el.row {
                            match (dec.const_u32(args[2]), dec.const_u32(args[3])) {
                                (Some(r), Some(c)) => {
                                    let flat = start_row
                                        .saturating_add(r)
                                        .saturating_mul(4)
                                        .saturating_add(u32::from(el.col))
                                        .saturating_add(c);
                                    if flat < ni {
                                        row_slice[(flat / 32) as usize] |= 1u32 << (flat % 32);
                                    }
                                }
                                (Some(r), None) => {
                                    let lo = start_row
                                        .saturating_add(r)
                                        .saturating_mul(4)
                                        .saturating_add(u32::from(el.col));
                                    let hi = lo.saturating_add(u32::from(el.cols)).min(ni);
                                    if lo < hi {
                                        set_bit_range(row_slice, lo, hi);
                                    }
                                }
                                (None, _) => {
                                    let lo = start_row
                                        .saturating_mul(4)
                                        .saturating_add(u32::from(el.col));
                                    if lo < ni {
                                        set_bit_range(row_slice, lo, ni);
                                    }
                                }
                            }
                        }
                    }
                    None => set_bit_range(row_slice, 0, ni),
                }
            }
        }
    }

    // Monotone fixed-point propagation over SSA def-use, control dependence,
    // Phi incoming branches, lane-dependent calls, and mutable memory.
    let mut changed = true;
    while changed {
        changed = false;
        for (b, blk) in dec.blocks.iter().enumerate() {
            if !post_reached[b] {
                for (x, xblk) in dec.blocks.iter().enumerate() {
                    if let DecTerm::CondBr(cond, t, f) = xblk.term
                        && t != f
                    {
                        changed |= or_val_into_slice(
                            &mut blk_cd[b * in_words..(b + 1) * in_words],
                            cond,
                            &val_in,
                            dec.base,
                            num_vals,
                            in_words,
                        );
                        changed |= or_within(&mut blk_cd, in_words, b, x);
                    }
                }
            } else {
                for &x in &cd_direct[b] {
                    if let DecTerm::CondBr(cond, ..) = dec.blocks[x].term {
                        changed |= or_val_into_slice(
                            &mut blk_cd[b * in_words..(b + 1) * in_words],
                            cond,
                            &val_in,
                            dec.base,
                            num_vals,
                            in_words,
                        );
                    }
                    changed |= or_within(&mut blk_cd, in_words, b, x);
                }
            }

            for inst in &blk.insts {
                match inst {
                    DecInst::Op3 { dst, ops, len } => {
                        for &op in &ops[..usize::from(*len)] {
                            changed |=
                                or_val_into_val(&mut val_in, *dst, op, dec.base, num_vals, in_words);
                        }
                    }
                    DecInst::Gep { dst, ops } => {
                        for &op in ops {
                            changed |=
                                or_val_into_val(&mut val_in, *dst, op, dec.base, num_vals, in_words);
                        }
                    }
                    DecInst::Phi { dst, incoming } => {
                        for &(arg, pred) in incoming {
                            changed |= or_val_into_val(
                                &mut val_in,
                                *dst,
                                arg,
                                dec.base,
                                num_vals,
                                in_words,
                            );
                            if pred < n_blocks {
                                changed |= bitset_or(
                                    &mut val_in[*dst * in_words..(*dst + 1) * in_words],
                                    &blk_cd[pred * in_words..(pred + 1) * in_words],
                                );
                                if let DecTerm::CondBr(cond, t, f) = dec.blocks[pred].term
                                    && t != f
                                {
                                    changed |= or_val_into_val(
                                        &mut val_in,
                                        *dst,
                                        cond,
                                        dec.base,
                                        num_vals,
                                        in_words,
                                    );
                                }
                            }
                        }
                    }
                    DecInst::Load { dst, ptr } => {
                        changed |=
                            or_val_into_val(&mut val_in, *dst, *ptr, dec.base, num_vals, in_words);
                        if !dec.is_const_global_ptr(*ptr) {
                            changed |= bitset_or(
                                &mut val_in[*dst * in_words..(*dst + 1) * in_words],
                                &mem_in,
                            );
                        }
                    }
                    DecInst::Store { ptr, val } => {
                        changed |= or_val_into_slice(
                            &mut mem_in,
                            *ptr,
                            &val_in,
                            dec.base,
                            num_vals,
                            in_words,
                        );
                        changed |= or_val_into_slice(
                            &mut mem_in,
                            *val,
                            &val_in,
                            dec.base,
                            num_vals,
                            in_words,
                        );
                        changed |=
                            bitset_or(&mut mem_in, &blk_cd[b * in_words..(b + 1) * in_words]);
                    }
                    DecInst::MemRmw { dst, ops, len } => {
                        for &op in &ops[..usize::from(*len)] {
                            changed |= or_val_into_slice(
                                &mut mem_in,
                                op,
                                &val_in,
                                dec.base,
                                num_vals,
                                in_words,
                            );
                            changed |=
                                or_val_into_val(&mut val_in, *dst, op, dec.base, num_vals, in_words);
                        }
                        changed |=
                            bitset_or(&mut mem_in, &blk_cd[b * in_words..(b + 1) * in_words]);
                        changed |= bitset_or(
                            &mut val_in[*dst * in_words..(*dst + 1) * in_words],
                            &mem_in,
                        );
                    }
                    DecInst::Call {
                        dst: Some(dst),
                        fn_val,
                        args,
                    } => {
                        for &arg in args {
                            changed |= or_val_into_val(
                                &mut val_in,
                                *dst,
                                arg,
                                dec.base,
                                num_vals,
                                in_words,
                            );
                        }
                        let op_name = dec.dx_op(*fn_val);
                        let lane_dependent = op_name.starts_with("wave")
                            || op_name.starts_with("quad")
                            || (op_name.starts_with("unary.")
                                && args
                                    .first()
                                    .and_then(|&a| dec.const_u32(a))
                                    .is_some_and(|code| (83..=86).contains(&code)));
                        if lane_dependent {
                            changed |= bitset_or(
                                &mut val_in[*dst * in_words..(*dst + 1) * in_words],
                                &blk_cd[b * in_words..(b + 1) * in_words],
                            );
                        }
                    }
                    DecInst::Call { dst: None, .. } => {}
                }
            }
        }
    }

    // Collect output dependencies (`storeOutput`, `discard`, GS stream emissions).
    let mut out_in = vec![0u32; no as usize * in_words];
    let mut discard_in = vec![0u32; in_words];
    let mut tmp = vec![0u32; in_words];

    for (b, blk) in dec.blocks.iter().enumerate() {
        for inst in &blk.insts {
            let DecInst::Call { fn_val, args, .. } = inst else {
                continue;
            };
            let op_name = dec.dx_op(*fn_val);
            if op_name.starts_with("storeOutput.") && args.len() >= 5 {
                tmp.fill(0);
                bitset_or(&mut tmp, &blk_cd[b * in_words..(b + 1) * in_words]);
                for &arg in &args[1..5] {
                    or_val_into_slice(&mut tmp, arg, &val_in, dec.base, num_vals, in_words);
                }
                match dec.const_u32(args[1]).and_then(|id| outputs.get(id as usize)) {
                    Some(el) => {
                        if let Some(start_row) = el.row {
                            match (dec.const_u32(args[2]), dec.const_u32(args[3])) {
                                (Some(r), Some(c)) => {
                                    let flat = start_row
                                        .saturating_add(r)
                                        .saturating_mul(4)
                                        .saturating_add(u32::from(el.col))
                                        .saturating_add(c);
                                    if flat < no {
                                        let o = flat as usize;
                                        bitset_or(
                                            &mut out_in[o * in_words..(o + 1) * in_words],
                                            &tmp,
                                        );
                                    }
                                }
                                (Some(r), None) => {
                                    let lo = start_row
                                        .saturating_add(r)
                                        .saturating_mul(4)
                                        .saturating_add(u32::from(el.col));
                                    let hi = lo.saturating_add(u32::from(el.cols)).min(no);
                                    for o in lo as usize..hi as usize {
                                        bitset_or(
                                            &mut out_in[o * in_words..(o + 1) * in_words],
                                            &tmp,
                                        );
                                    }
                                }
                                (None, _) => {
                                    let lo = start_row
                                        .saturating_mul(4)
                                        .saturating_add(u32::from(el.col));
                                    for o in lo as usize..no as usize {
                                        bitset_or(
                                            &mut out_in[o * in_words..(o + 1) * in_words],
                                            &tmp,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    None => {
                        for o in 0..no as usize {
                            bitset_or(&mut out_in[o * in_words..(o + 1) * in_words], &tmp);
                        }
                    }
                }
            } else if matches!(
                op_name,
                "discard" | "emitStream" | "cutStream" | "emitThenCutStream"
            ) {
                bitset_or(&mut discard_in, &blk_cd[b * in_words..(b + 1) * in_words]);
                for &arg in args.get(1..).unwrap_or(&[]) {
                    or_val_into_slice(&mut discard_in, arg, &val_in, dec.base, num_vals, in_words);
                }
            }
        }
    }

    if discard_in.iter().any(|&w| w != 0) {
        for o in 0..no as usize {
            bitset_or(&mut out_in[o * in_words..(o + 1) * in_words], &discard_in);
        }
    }

    // Transpose `out_in[o]` (bit `i`) -> `deps[i * out_words + k]` (bit `o`).
    let out_words = no.div_ceil(32) as usize;
    let mut deps = vec![0u32; ni as usize * out_words];
    for o in 0..no as usize {
        let out_word = o / 32;
        let out_bit = 1u32 << (o % 32);
        let row = &out_in[o * in_words..(o + 1) * in_words];
        for (iw, &bits) in row.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                let i = iw * 32 + tz;
                if i < ni as usize {
                    deps[i * out_words + out_word] |= out_bit;
                }
                m &= m - 1;
            }
        }
    }
    deps
}

#[cfg(test)]
mod tests {
    use super::super::bitcode::{Bin, Cast, Term, pred};
    use super::*;
    use crate::dxbc::{Container, FourCC};

    fn el(name: &str, row: u32, col: u8, cols: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col,
            cols,
            usage: 0,
            half: false,
        }
    }

    fn load_f32(s: &mut Shader, id: u32, col: u8) -> V {
        let entry = s.entry;
        let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
        let f32t = s.t.f32;
        s.op(entry, "loadInput.f32", Attr::ReadNone, f32t, 4, &args)
    }

    fn store_f32(s: &mut Shader, block: usize, id: u32, col: u8, val: V) {
        let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col), val];
        let void = s.t.void;
        s.op(block, "storeOutput.f32", Attr::NoUnwind, void, 5, &args);
    }

    fn psv_dep_words(dxil: &[u8], in_vectors: usize, out_vectors: usize) -> Vec<u32> {
        let c = Container::parse(dxil).unwrap();
        let psv = c.part(FourCC::PSV0).unwrap().data;
        let per = (out_vectors * 4).div_ceil(32);
        let words = in_vectors * 4 * per;
        let tail = &psv[psv.len() - words * 4..];
        tail.chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    fn sfi0_features(dxil: &[u8]) -> u64 {
        let c = Container::parse(dxil).unwrap();
        let sfi0 = c.part(FourCC::SFI0).unwrap().data;
        u64::from_le_bytes(sfi0.try_into().unwrap())
    }

    fn validate_dxil(bytes: &[u8]) {
        #[cfg(windows)]
        if let Ok(mut v) = super::super::validator::Validator::load(
            super::super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut bytes.to_vec()).unwrap();
        }
        #[cfg(not(windows))]
        let _ = bytes;
    }

    struct ViewLimitGuard(Option<u32>);

    impl Drop for ViewLimitGuard {
        fn drop(&mut self) {
            VIEW_LIMIT_HERE.set(self.0);
        }
    }

    #[test]
    fn view_id_deps_sparse_independent_channels_and_attribute_at_vertex() {
        let mut s = Shader::new(true);
        // Row 0: TEXCOORD0 (xyzw), reading x/y/z (w unused).
        // Row 1: TEXCOORD1 (xy, constant, attributeAtVertex) + TEXCOORD2 (zw, constant, loadInput).
        s.inputs = vec![
            SigElement {
                usage: 0b0111,
                ..el("TEXCOORD", 0, 0, 4)
            },
            SigElement {
                index: 1,
                interp: 1,
                usage: 0b0001,
                ..el("TEXCOORD", 1, 0, 2)
            },
            SigElement {
                index: 2,
                interp: 1,
                usage: 0b0001,
                ..el("TEXCOORD", 1, 2, 2)
            },
        ];
        // Row 0: SV_Target0 (xyzw), Row 1: SV_Target1 (x written), plus unallocated SV_Depth.
        s.outputs = vec![
            SigElement {
                kind: 16,
                interp: 0,
                usage: 0b1111,
                ..el("SV_Target", 0, 0, 4)
            },
            SigElement {
                index: 1,
                kind: 16,
                interp: 0,
                usage: 0b0001,
                ..el("SV_Target", 1, 0, 4)
            },
            SigElement {
                name: "SV_Depth".into(),
                index: 0,
                kind: 17,
                comp: 9,
                interp: 0,
                row: None,
                col: 0,
                cols: 1,
                usage: 1,
                half: false,
            },
        ];
        s.flags |= flags::BARYCENTRICS;

        let b = s.entry;
        let in0_x = load_f32(&mut s, 0, 0); // scalar 0
        let in0_y = load_f32(&mut s, 0, 1); // scalar 1
        let in0_z = load_f32(&mut s, 0, 2); // scalar 2
        let f32t = s.t.f32;
        let attr_args = [s.m.i32(1), s.m.i32(0), s.m.i8(0), s.m.i8(0)];
        let in1_x = s.op(b, "attributeAtVertex.f32", Attr::ReadNone, f32t, 137, &attr_args); // scalar 4
        let in2_z = load_f32(&mut s, 2, 0); // row 1, col 2 => scalar 6

        let sum = s.m.bin(b, Bin::Add, in0_x, in0_z);
        let one = s.m.f32(1.0f32.to_bits());
        let half = s.m.f32(0.5f32.to_bits());
        store_f32(&mut s, b, 0, 0, sum); // out 0 <- in 0, 2
        store_f32(&mut s, b, 0, 1, in0_y); // out 1 <- in 1
        store_f32(&mut s, b, 0, 2, one); // out 2 <- const
        store_f32(&mut s, b, 0, 3, in1_x); // out 3 <- in 4
        store_f32(&mut s, b, 1, 0, in2_z); // out 4 <- in 6
        store_f32(&mut s, b, 2, 0, half); // SV_Depth (unallocated)
        s.m.terminate(b, Term::Ret);

        let dxil = s.finish();
        assert_eq!(
            psv_dep_words(&dxil, 2, 2),
            vec![
                1 << 0, // in 0 -> out 0
                1 << 1, // in 1 -> out 1
                1 << 0, // in 2 -> out 0
                0,      // in 3 unused
                1 << 3, // in 4 (attributeAtVertex) -> out 3
                0,      // in 5 unused
                1 << 4, // in 6 (packed col 2) -> out 4
                0,      // in 7 unused
            ]
        );
        validate_dxil(&dxil);
    }

    #[test]
    fn view_id_deps_control_flow_and_phi_diamond() {
        let mut s = Shader::new(true);
        s.inputs = vec![SigElement {
            usage: 0b0111,
            ..el("TEXCOORD", 0, 0, 4)
        }];
        s.outputs = vec![SigElement {
            kind: 16,
            interp: 0,
            usage: 0b0111,
            ..el("SV_Target", 0, 0, 4)
        }];

        let entry = s.entry;
        let then_store = s.m.new_block();
        let after_store = s.m.new_block();
        let phi_then = s.m.new_block();
        let phi_else = s.m.new_block();
        let merge = s.m.new_block();

        let in0 = load_f32(&mut s, 0, 0);
        let in1 = load_f32(&mut s, 0, 1);
        let in2 = load_f32(&mut s, 0, 2);
        let zero = s.m.f32(0.0f32.to_bits());
        let one = s.m.f32(1.0f32.to_bits());
        let two = s.m.f32(2.0f32.to_bits());

        // Control-dependent store: if (in0 > 0) out1 = 1.0
        let c0 = s.m.cmp(entry, pred::OGT, in0, zero);
        s.m.terminate(entry, Term::CondBr(c0, then_store, after_store));
        store_f32(&mut s, then_store, 0, 1, one);
        s.m.terminate(then_store, Term::Br(after_store));

        // Phi-merged diamond with constant arms: v = (in2 > 0) ? 1.0 : 2.0
        let c2 = s.m.cmp(after_store, pred::OGT, in2, zero);
        s.m.terminate(after_store, Term::CondBr(c2, phi_then, phi_else));
        s.m.terminate(phi_then, Term::Br(merge));
        s.m.terminate(phi_else, Term::Br(merge));

        let phi = s.m.phi(merge, s.t.f32);
        s.m.set_phi(phi, vec![(one, phi_then), (two, phi_else)]);
        store_f32(&mut s, merge, 0, 0, in1); // out0 <- in1 only
        store_f32(&mut s, merge, 0, 2, phi); // out2 <- in2 via phi control dependence
        s.m.terminate(merge, Term::Ret);

        let dxil = s.finish();
        assert_eq!(
            psv_dep_words(&dxil, 1, 1),
            vec![
                1 << 1, // in0 -> out1 only (control-dependent store)
                1 << 0, // in1 -> out0 only (independent)
                1 << 2, // in2 -> out2 only (phi diamond control dependence)
                0,      // in3 unused
            ]
        );
        validate_dxil(&dxil);
    }

    #[test]
    fn view_id_deps_discard_and_memory_flows() {
        // Part A: `dx.op.discard` causes its condition inputs to affect all PS outputs,
        // while an immutable `constant_global` lookup depends only on its index.
        let mut s = Shader::new(true);
        s.inputs = vec![SigElement {
            usage: 0b0011,
            ..el("TEXCOORD", 0, 0, 4)
        }];
        s.outputs = vec![SigElement {
            kind: 16,
            interp: 0,
            usage: 0b0011,
            ..el("SV_Target", 0, 0, 4)
        }];
        let b = s.entry;
        let in0 = load_f32(&mut s, 0, 0);
        let in1 = load_f32(&mut s, 0, 1);
        let half = s.m.f32(0.5f32.to_bits());
        let kill = s.m.cmp(b, pred::OLT, in0, half);
        let void = s.t.void;
        s.op(b, "discard", Attr::NoUnwind, void, 82, &[kill]);

        let elems: Vec<V> = [10u32, 20, 30, 40].iter().map(|&w| s.m.i32(w)).collect();
        let arr = s.m.array(4, s.t.i32);
        let init = s.m.aggregate(arr, &elems);
        let lut = s.m.constant_global("lut", init);
        let idx = s.m.cast(b, Cast::Bitcast, in1, s.t.i32);
        let mask3 = s.m.i32(3);
        let idx = s.m.bin(b, Bin::And, idx, mask3);
        let ptr = s.m.element(b, lut, idx);
        let lut_val = s.m.load(b, ptr);
        let lut_f = s.m.cast(b, Cast::Bitcast, lut_val, s.t.f32);
        let one = s.m.f32(1.0f32.to_bits());
        store_f32(&mut s, b, 0, 0, lut_f);
        store_f32(&mut s, b, 0, 1, one);
        s.m.terminate(b, Term::Ret);

        let dxil = s.finish();
        assert_eq!(
            psv_dep_words(&dxil, 1, 1),
            vec![
                0b1111, // in0 feeds discard -> affects all 4 output scalars
                1 << 0, // in1 feeds constant_global LUT -> out0 only
                0,
                0,
            ]
        );
        validate_dxil(&dxil);

        // Part B: Mutable `@lds` store/load conservatively propagates stored inputs
        // to any mutable load without polluting immutable `constant_global` loads or
        // direct channels.
        let mut s = Shader::new(false);
        s.lds_dwords = 4;
        s.inputs = vec![SigElement {
            usage: 0b0111,
            ..el("TEXCOORD", 0, 0, 4)
        }];
        s.outputs = vec![SigElement {
            kind: 3,
            interp: 0,
            usage: 0b0111,
            ..el("SV_Position", 0, 0, 4)
        }];
        let b = s.entry;
        let in0 = load_f32(&mut s, 0, 0);
        let in1 = load_f32(&mut s, 0, 1);
        let in2 = load_f32(&mut s, 0, 2);

        let lds = s.lds();
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let p0 = s.m.element(b, lds, zero);
        let p1 = s.m.element(b, lds, one);
        let in0_i = s.m.cast(b, Cast::Bitcast, in0, s.t.i32);
        s.m.store(b, p0, in0_i);
        let lds_loaded = s.m.load(b, p1);
        let lds_f = s.m.cast(b, Cast::Bitcast, lds_loaded, s.t.f32);

        let elems: Vec<V> = [1u32, 2, 3, 4].iter().map(|&w| s.m.i32(w)).collect();
        let arr = s.m.array(4, s.t.i32);
        let init = s.m.aggregate(arr, &elems);
        let lut = s.m.constant_global("lut", init);
        let in1_i = s.m.cast(b, Cast::Bitcast, in1, s.t.i32);
        let mask3 = s.m.i32(3);
        let in1_m = s.m.bin(b, Bin::And, in1_i, mask3);
        let lut_p = s.m.element(b, lut, in1_m);
        let lut_v = s.m.load(b, lut_p);
        let lut_f = s.m.cast(b, Cast::Bitcast, lut_v, s.t.f32);

        store_f32(&mut s, b, 0, 0, lds_f); // out0 <- mutable @lds (depends on in0)
        store_f32(&mut s, b, 0, 1, lut_f); // out1 <- immutable @lut[in1] (in1 only!)
        store_f32(&mut s, b, 0, 2, in2); // out2 <- in2 only
        s.m.terminate(b, Term::Ret);

        let dxil = s.finish();
        assert_eq!(
            psv_dep_words(&dxil, 1, 1),
            vec![
                1 << 0, // in0 -> out0 via mutable @lds
                1 << 1, // in1 -> out1 via immutable LUT (unpolluted by @lds)
                1 << 2, // in2 -> out2 directly
                0,
            ]
        );
    }

    #[test]
    fn heap_handle_at_elides_const_and_bounded_clamps_and_dedups() {
        let _guard = ViewLimitGuard(VIEW_LIMIT_HERE.replace(Some(999_999)));
        let mut s = Shader::new(false);
        s.user_data = 4;
        let entry = s.entry;
        let child = s.m.new_block();
        let ud = s.user_data_handle();
        let zero = s.m.i32(0);
        let cbuf_ret = s.t.cbuf_ret;
        let loaded = s.op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            cbuf_ret,
            59,
            &[ud, zero],
        );
        let dyn_idx = s.m.extract(entry, loaded, 0);

        // 1. Constant view indices (both `< cap` and `> cap`) emit 0 UMin clamps.
        let c_small = s.m.i32(42);
        let c_over = s.m.i32(2_000_000);
        let _ = s.heap_handle_at(entry, c_small, false, false, (11, 0), false);
        let _ = s.heap_handle_at(entry, c_over, false, false, (11, 0), false);
        // 2. Constant sampler index emits 0 UMin clamps.
        let c_smp = s.m.i32(100);
        let _ = s.heap_handle_at(entry, c_smp, true, false, (14, 0), false);
        // 3. Statically bounded view (`dyn & 0xFFFF <= 999_999`) and sampler
        //    (`dyn & 0x7FF <= 2047`) indices emit 0 UMin clamps.
        let mask_view = s.m.i32(0xFFFF);
        let bounded_view = s.m.bin(entry, Bin::And, dyn_idx, mask_view);
        let _ = s.heap_handle_at(entry, bounded_view, false, false, (11, 0), false);
        let mask_smp = s.m.i32(0x7FF);
        let bounded_smp = s.m.bin(entry, Bin::And, dyn_idx, mask_smp);
        let _ = s.heap_handle_at(entry, bounded_smp, true, false, (14, 0), false);
        assert_eq!(s.m.call_count("dx.op.binary.i32"), 0);

        // 4. Unbounded dynamic view index emits 1 UMin clamp, reused across
        //    both the entry block and a dominated child block.
        let _ = s.heap_handle_at(entry, dyn_idx, false, false, (11, 0), false);
        let _ = s.heap_handle_at(entry, dyn_idx, false, false, (13, 64), false);
        s.m.terminate(entry, Term::Br(child));
        let _ = s.heap_handle_at(child, dyn_idx, false, false, (11, 0), false);
        assert_eq!(s.m.call_count("dx.op.binary.i32"), 1);

        // 5. Dynamic sampler index bounded only to 4095 (`> 2047`) still clamps.
        let mask_over_smp = s.m.i32(0xFFF);
        let over_smp = s.m.bin(child, Bin::And, dyn_idx, mask_over_smp);
        let _ = s.heap_handle_at(child, over_smp, true, false, (14, 0), false);
        assert_eq!(s.m.call_count("dx.op.binary.i32"), 2);
    }

    #[test]
    fn wave_ops_flag_cleared_when_only_deriv_survives() {
        // Subcase A: dead `quadReadLaneAt` + live `dx.op.unary.f32(DerivCoarseX=83)`
        // sheds `flags::WAVE_OPS` from both DXIL metadata and `SFI0`.
        let mut s = Shader::new(true);
        s.inputs = vec![SigElement {
            usage: 0b0001,
            ..el("TEXCOORD", 0, 0, 4)
        }];
        s.outputs = vec![SigElement {
            kind: 16,
            interp: 0,
            usage: 0b0001,
            ..el("SV_Target", 0, 0, 4)
        }];
        s.flags |= flags::WAVE_OPS;
        let b = s.entry;
        let x = load_f32(&mut s, 0, 0);
        let lane1 = s.m.i32(1);
        let f32t = s.t.f32;
        let _dead_quad = s.op(b, "quadReadLaneAt.f32", Attr::NoUnwind, f32t, 122, &[x, lane1]);
        let dx = s.op(b, "unary.f32", Attr::ReadNone, f32t, 83, &[x]);
        store_f32(&mut s, b, 0, 0, dx);
        s.m.terminate(b, Term::Ret);

        let dxil = s.finish();
        assert_eq!(
            sfi0_features(&dxil) & 0x4000,
            0,
            "WAVE_OPS must be cleared when only dx.op.unary(DerivCoarseX) survives"
        );
        validate_dxil(&dxil);

        // Subcase B: live `quadReadLaneAt` retains `flags::WAVE_OPS`.
        let mut s = Shader::new(true);
        s.inputs = vec![SigElement {
            usage: 0b0001,
            ..el("TEXCOORD", 0, 0, 4)
        }];
        s.outputs = vec![SigElement {
            kind: 16,
            interp: 0,
            usage: 0b0001,
            ..el("SV_Target", 0, 0, 4)
        }];
        s.flags |= flags::WAVE_OPS;
        let b = s.entry;
        let x = load_f32(&mut s, 0, 0);
        let lane1 = s.m.i32(1);
        let f32t = s.t.f32;
        let live_quad = s.op(b, "quadReadLaneAt.f32", Attr::NoUnwind, f32t, 122, &[x, lane1]);
        store_f32(&mut s, b, 0, 0, live_quad);
        s.m.terminate(b, Term::Ret);

        let dxil = s.finish();
        assert_ne!(
            sfi0_features(&dxil) & 0x4000,
            0,
            "WAVE_OPS must stay set when quadReadLaneAt survives"
        );
        validate_dxil(&dxil);

        // Subcase C: eagerly set `WAVE_OPS` with only `dx.op.unary.f32(DerivFineY=86)`
        // (no quad op ever emitted) also sheds `WAVE_OPS`.
        let mut s = Shader::new(true);
        s.inputs = vec![SigElement {
            usage: 0b0001,
            ..el("TEXCOORD", 0, 0, 4)
        }];
        s.outputs = vec![SigElement {
            kind: 16,
            interp: 0,
            usage: 0b0001,
            ..el("SV_Target", 0, 0, 4)
        }];
        s.flags |= flags::WAVE_OPS;
        let b = s.entry;
        let x = load_f32(&mut s, 0, 0);
        let f32t = s.t.f32;
        let dy = s.op(b, "unary.f32", Attr::ReadNone, f32t, 86, &[x]);
        store_f32(&mut s, b, 0, 0, dy);
        s.m.terminate(b, Term::Ret);

        let dxil = s.finish();
        assert_eq!(
            sfi0_features(&dxil) & 0x4000,
            0,
            "WAVE_OPS must be cleared when only dx.op.unary(DerivFineY) is emitted"
        );
        validate_dxil(&dxil);
    }
}
