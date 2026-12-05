//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`portside_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::{CStr, CString};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use portside_shader::emit::{
    ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE, USER_ROOT_SRV, USER_ROOT_UAV,
};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR};

use super::{Shader, Translated};
use crate::host::host;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    pub(super) blend: D3D12_BLEND_DESC,
    pub(super) sample_mask: u32,
    pub(super) rasterizer: D3D12_RASTERIZER_DESC,
    pub(super) depth: D3D12_DEPTH_STENCIL_DESC,
    pub(super) depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    pub(super) inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    pub(super) names: Vec<CString>,
    pub(super) strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    pub(super) depth_format: DXGI_FORMAT,
    pub(super) samples: DXGI_SAMPLE_DESC,
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

impl GraphicsState {
    /// Whether the draws are a pass over the screen: no vertex input, no
    /// depth or stencil, a target. Such passes fill tables once; their shaders
    /// are few. (After Belobug/Portside-Belobug-AMD 18e57db8.)
    pub(crate) fn screen_pass(&self) -> bool {
        self.inputs.is_empty()
            && (self.depth_format == DXGI_FORMAT_UNKNOWN
                || !self.depth.DepthEnable.as_bool() && !self.depth.StencilEnable.as_bool())
            && self.targets.NumRenderTargets > 0
            && self.topology == D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => {}
            }
        }
    }

    /// Everything the state holds, hashed directly in binary without heap
    /// formatting allocations (used for pipeline keys and library names).
    pub(crate) fn hash_into(&self, h: &mut blake3::Hasher) {
        h.update(b"gs-v1");
        h.update(&self.blend.AlphaToCoverageEnable.0.to_le_bytes());
        h.update(&self.blend.IndependentBlendEnable.0.to_le_bytes());
        for rt in &self.blend.RenderTarget {
            for w in [
                rt.BlendEnable.0 as u32,
                rt.LogicOpEnable.0 as u32,
                rt.SrcBlend.0 as u32,
                rt.DestBlend.0 as u32,
                rt.BlendOp.0 as u32,
                rt.SrcBlendAlpha.0 as u32,
                rt.DestBlendAlpha.0 as u32,
                rt.BlendOpAlpha.0 as u32,
                rt.LogicOp.0 as u32,
                u32::from(rt.RenderTargetWriteMask),
            ] {
                h.update(&w.to_le_bytes());
            }
        }
        h.update(&self.sample_mask.to_le_bytes());
        let r = &self.rasterizer;
        for w in [
            r.FillMode.0 as u32,
            r.CullMode.0 as u32,
            r.FrontCounterClockwise.0 as u32,
            r.DepthBias as u32,
            r.DepthBiasClamp.to_bits(),
            r.SlopeScaledDepthBias.to_bits(),
            r.DepthClipEnable.0 as u32,
            r.MultisampleEnable.0 as u32,
            r.AntialiasedLineEnable.0 as u32,
            r.ForcedSampleCount,
            r.ConservativeRaster.0 as u32,
        ] {
            h.update(&w.to_le_bytes());
        }
        let d = &self.depth;
        for w in [
            d.DepthEnable.0 as u32,
            d.DepthWriteMask.0 as u32,
            d.DepthFunc.0 as u32,
            d.StencilEnable.0 as u32,
            u32::from(d.StencilReadMask),
            u32::from(d.StencilWriteMask),
            d.FrontFace.StencilFailOp.0 as u32,
            d.FrontFace.StencilDepthFailOp.0 as u32,
            d.FrontFace.StencilPassOp.0 as u32,
            d.FrontFace.StencilFunc.0 as u32,
            d.BackFace.StencilFailOp.0 as u32,
            d.BackFace.StencilDepthFailOp.0 as u32,
            d.BackFace.StencilPassOp.0 as u32,
            d.BackFace.StencilFunc.0 as u32,
            u32::from(self.depth_bounds),
        ] {
            h.update(&w.to_le_bytes());
        }
        h.update(&(self.inputs.len() as u32).to_le_bytes());
        for (e, name) in self.inputs.iter().zip(&self.names) {
            let bytes = name.as_bytes();
            h.update(&(bytes.len() as u32).to_le_bytes());
            h.update(bytes);
            for w in [
                e.SemanticIndex,
                e.Format.0 as u32,
                e.InputSlot,
                e.AlignedByteOffset,
                e.InputSlotClass.0 as u32,
                e.InstanceDataStepRate,
            ] {
                h.update(&w.to_le_bytes());
            }
        }
        h.update(&(self.strip_cut.0 as u32).to_le_bytes());
        h.update(&(self.topology.0 as u32).to_le_bytes());
        h.update(&self.targets.NumRenderTargets.to_le_bytes());
        for f in &self.targets.RTFormats {
            h.update(&(f.0 as u32).to_le_bytes());
        }
        h.update(&(self.depth_format.0 as u32).to_le_bytes());
        h.update(&self.samples.Count.to_le_bytes());
        h.update(&self.samples.Quality.to_le_bytes());
    }

    /// 32-byte binary digest of [`GraphicsState`], allocation-free.
    pub(crate) fn state_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        self.hash_into(&mut h);
        *h.finalize().as_bytes()
    }

    /// Everything the state holds, as text (used by tests).
    #[cfg(test)]
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // An appended element starts at the next multiple of
                // min(4, its size) after the previous one, where D3D12 (and
                // vkd3d) place it; the host pipeline gets the title's
                // descriptions, so the offsets read here must match.
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                        .checked_next_multiple_of(bytes.clamp(1, 4))
                        .unwrap_or(u32::MAX)
                } else {
                    e.AlignedByteOffset
                };
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }

    /// Short depth, stencil, cull, and blend summary for frame listings and
    /// diagnostics (`HostPipeline::state`).
    fn state_text(&self, depth_bounds: bool) -> String {
        let (d, r, b) = (&self.depth, &self.rasterizer, &self.blend.RenderTarget[0]);
        let (ff, bf) = (&d.FrontFace, &d.BackFace);
        let bounds = if depth_bounds { " bounds true" } else { "" };
        format!(
            "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} \
             front [fail {} depth-fail {} pass {} func {}] back [fail {} depth-fail {} pass {} func {}]; \
             cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
            d.DepthEnable.as_bool(),
            d.DepthWriteMask.0,
            d.DepthFunc.0,
            d.StencilEnable.as_bool(),
            d.StencilReadMask,
            d.StencilWriteMask,
            ff.StencilFailOp.0,
            ff.StencilDepthFailOp.0,
            ff.StencilPassOp.0,
            ff.StencilFunc.0,
            bf.StencilFailOp.0,
            bf.StencilDepthFailOp.0,
            bf.StencilPassOp.0,
            bf.StencilFunc.0,
            r.CullMode.0,
            r.FrontCounterClockwise.as_bool(),
            b.BlendEnable.as_bool(),
            b.SrcBlend.0,
            b.DestBlend.0,
            b.BlendOp.0,
            b.RenderTargetWriteMask
        )
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// Whether the title's root SRVs are bound as one-view tables of the
/// buffer's host copy, whose reads past its end return zeros, rather than
/// as root descriptors, which have no size: a mesh shader's vertex fetch
/// has no record limit, and a read past the copy reaches whatever the host
/// placed after it (memory it has freed: the device is removed, upstream
/// PR #493). `PORTSIDE_ROOT_SRV_DIRECT=1` goes back to root descriptors.
#[inline]
pub(crate) fn bounded_root_srvs() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_bounded_root_srvs(&STATE),
    }
}

#[cold]
#[inline(never)]
fn init_bounded_root_srvs(state: &AtomicU8) -> bool {
    let on = std::env::var_os("PORTSIDE_ROOT_SRV_DIRECT").is_none();
    state.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Cached check for `PORTSIDE_BVH_QUARANTINE=1`, matching
/// [`super::builder_quarantined`].
#[inline]
fn bvh_quarantine_on() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_bvh_quarantine(&STATE),
    }
}

#[cold]
#[inline(never)]
fn init_bvh_quarantine(state: &AtomicU8) -> bool {
    let on = std::env::var_os("PORTSIDE_BVH_QUARANTINE").is_some_and(|v| v == "1");
    state.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// One per-record root argument written into a multi-argument indirect record
/// (`crate::indirect::merge`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum MultiArg {
    /// `D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT` (`DestOffsetIn32BitValues = 0`).
    UserData { stage: u8, param: u32, dwords: u32 },
    /// `D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW` (8 B, 256 B-aligned GPU VA).
    RootCbv { slot: u8, param: u32 },
    /// `D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW` (only when `!bounded_root_srvs()`).
    RootSrv { slot: u8, param: u32, biased: bool },
    /// `D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW` (only when `!bounded_root_srvs()`).
    RootUav { stage: u8, slot: u8, param: u32 },
}

/// Static per-pipeline layout and cached command signatures for multi-argument
/// `ExecuteIndirect` merging.
pub(crate) struct MultiPlan {
    /// Root arguments in strictly ascending `RootParameterIndex` order.
    pub(crate) args: Vec<MultiArg>,
    /// Total 32-bit dwords of all root arguments in `args` (`1..=64`).
    pub(crate) payload_dwords: u32,
    /// Sorted, deduplicated title root slots bound as 1-view descriptor tables
    /// (`bounded_root_srvs() == true`); must not change across a merged run.
    pub(crate) tabled_views: Vec<u8>,
    /// Cached multi-argument signatures tied to `HostPipeline::root`:
    /// `[0]` = primary kind (`DRAW` / `DISPATCH` / `DISPATCH_MESH`),
    /// `[1]` = secondary kind (`DRAW_INDEXED` for non-mesh graphics).
    sigs: [std::sync::OnceLock<Option<ID3D12CommandSignature>>; 2],
}

// SAFETY: `ID3D12CommandSignature` is free-threaded.
unsafe impl Send for MultiPlan {}
// SAFETY: as above.
unsafe impl Sync for MultiPlan {}

struct StageLayout<'a> {
    uses_memory: bool,
    user_data: Option<(u32, u32)>,
    root_cbvs: &'a [(u8, u32)],
    root_srvs: &'a [(u8, u32)],
    root_srvs_biased: &'a [bool],
    root_uavs: &'a [(u8, u32)],
}

impl MultiPlan {
    /// Builds a `MultiPlan` from a pipeline's already-constructed `stages`.
    /// Returns `None` if the pipeline uses `SLOT_MEMORY`, has 0 varying root
    /// dwords, or exceeds the 64-dword D3D12 root-signature limit.
    pub(crate) fn build(stages: &[Stage]) -> Option<Self> {
        fn to_layout(stage: &Stage) -> StageLayout<'_> {
            StageLayout {
                uses_memory: stage.uses_memory,
                user_data: stage.user_data,
                root_cbvs: &stage.root_cbvs,
                root_srvs: &stage.root_srvs,
                root_srvs_biased: &stage.root_srvs_biased,
                root_uavs: &stage.root_uavs,
            }
        }
        let bounded = bounded_root_srvs();
        match stages {
            [] => None,
            [s0] => Self::build_with(&[to_layout(s0)], bounded),
            [s0, s1] => Self::build_with(&[to_layout(s0), to_layout(s1)], bounded),
            _ => {
                let layouts: Vec<StageLayout<'_>> = stages.iter().map(to_layout).collect();
                Self::build_with(&layouts, bounded)
            }
        }
    }

    fn build_with(stages: &[StageLayout<'_>], bounded: bool) -> Option<Self> {
        use portside_shader::emit::{SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, SLOT_TABLE_STRIDES};
        let mut args = Vec::new();
        let mut tabled_views = Vec::new();
        let mut payload_dwords = 0u32;

        for (stage_idx, stage) in stages.iter().enumerate() {
            if stage.uses_memory {
                return None;
            }
            if let Some((param, dwords)) = stage.user_data
                && dwords > 0
            {
                args.push(MultiArg::UserData {
                    stage: stage_idx as u8,
                    param,
                    dwords,
                });
                payload_dwords = payload_dwords.checked_add(dwords)?;
            }
            for &(slot, param) in stage.root_cbvs {
                args.push(MultiArg::RootCbv { slot, param });
                payload_dwords = payload_dwords.checked_add(2)?;
            }
            for (i, &(slot, param)) in stage.root_srvs.iter().enumerate() {
                if slot == SLOT_STRIDES || slot == SLOT_TABLE_STRIDES || slot == SLOT_MEMORY {
                    continue;
                }
                if bounded {
                    tabled_views.push(slot);
                } else {
                    let biased = stage.root_srvs_biased.get(i).copied().unwrap_or(false);
                    args.push(MultiArg::RootSrv { slot, param, biased });
                    payload_dwords = payload_dwords.checked_add(2)?;
                }
            }
            for &(slot, param) in stage.root_uavs {
                if slot == SLOT_FAULTS {
                    continue;
                }
                if bounded {
                    tabled_views.push(slot);
                } else {
                    args.push(MultiArg::RootUav {
                        stage: stage_idx as u8,
                        slot,
                        param,
                    });
                    payload_dwords = payload_dwords.checked_add(2)?;
                }
            }
        }
        if payload_dwords == 0 || payload_dwords > 64 {
            return None;
        }
        tabled_views.sort_unstable();
        tabled_views.dedup();
        Some(Self {
            args,
            payload_dwords,
            tabled_views,
            sigs: [std::sync::OnceLock::new(), std::sync::OnceLock::new()],
        })
    }

    /// Tightly packed byte stride of one multi-argument record for `kind`
    /// (`0` draw, `1` indexed draw, `2` dispatch, `10` mesh dispatch).
    #[inline]
    pub(crate) fn stride(&self, kind: u32) -> Option<u32> {
        let action_bytes = crate::indirect::min_stride(kind)?;
        Some(self.payload_dwords * 4 + action_bytes)
    }
}

/// Creates a D3D12 multi-argument `ID3D12CommandSignature` bound to `root`.
pub(crate) fn create_multi_signature(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    args: &[MultiArg],
    kind: u32,
    stride: u32,
) -> Option<ID3D12CommandSignature> {
    let make_desc = |arg: MultiArg| match arg {
        MultiArg::UserData { param, dwords, .. } => D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: param,
                    DestOffsetIn32BitValues: 0,
                    Num32BitValuesToSet: dwords,
                },
            },
        },
        MultiArg::RootCbv { param, .. } => D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                ConstantBufferView: D3D12_INDIRECT_ARGUMENT_DESC_0_2 {
                    RootParameterIndex: param,
                },
            },
        },
        MultiArg::RootSrv { param, .. } => D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                ShaderResourceView: D3D12_INDIRECT_ARGUMENT_DESC_0_3 {
                    RootParameterIndex: param,
                },
            },
        },
        MultiArg::RootUav { param, .. } => D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                UnorderedAccessView: D3D12_INDIRECT_ARGUMENT_DESC_0_4 {
                    RootParameterIndex: param,
                },
            },
        },
    };
    let tail = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let mut stack = [D3D12_INDIRECT_ARGUMENT_DESC::default(); 16];
    let mut heap = Vec::new();
    let descs: &[D3D12_INDIRECT_ARGUMENT_DESC] = if args.len() < stack.len() {
        for (dst, &arg) in stack.iter_mut().zip(args) {
            *dst = make_desc(arg);
        }
        stack[args.len()] = tail;
        &stack[..args.len() + 1]
    } else {
        heap.reserve(args.len() + 1);
        heap.extend(args.iter().copied().map(make_desc));
        heap.push(tail);
        &heap
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: descs.len() as u32,
        pArgumentDescs: descs.as_ptr(),
        NodeMask: 0,
    };
    let mut sig: Option<ID3D12CommandSignature> = None;
    // SAFETY: `descs` and `root` are live; `pRootSignature` is required because
    // `descs` modifies root arguments.
    match unsafe { device.CreateCommandSignature(&desc, root, &mut sig) } {
        Ok(()) => sig,
        Err(e) => {
            tracing::warn!(
                error = %e,
                kind,
                stride,
                args = descs.len(),
                "multi-argument command signature refused"
            );
            None
        }
    }
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Parallel to `root_srvs`: whether the stage reads `USER_VIEW_BIAS` for that slot.
    pub(crate) root_srvs_biased: Vec<bool>,
    /// Root UAVs: one-view tables like the SRVs (or root descriptors with
    /// `PORTSIDE_ROOT_SRV_DIRECT=1`).
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// Title root SRV/UAV slots lowered to SM 6.6 `ResourceDescriptorHeap[idx]`
    /// via `USER_ROOT_SRV` / `USER_ROOT_UAV` in `user_data`: `(slot, is_uav, biased)`.
    pub(crate) heap_root_views: Vec<(u8, bool, bool)>,
    /// Precomputed `translated().host.root_srvs.contains(&SLOT_MEMORY)`.
    pub(crate) uses_memory: bool,
    /// Direct pointer into `shader`'s initialized `OnceLock<Option<Translated>>`
    /// so hot draw-path `Stage::translated()` avoids out-of-line `OnceLock` loads.
    translated: NonNull<Translated>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Translated>();
};

// SAFETY: `translated` points into `self.shader`'s immutable initialized
// `OnceLock<Option<Translated>>`, `self.shader` keeps the `Shader` alive at a
// fixed heap address for the lifetime of `Stage`, and `Translated: Send + Sync`.
unsafe impl Send for Stage {}
// SAFETY: as above.
unsafe impl Sync for Stage {}

impl Stage {
    #[inline]
    pub(crate) fn translated(&self) -> &Translated {
        // SAFETY: `self.translated` was obtained from `self.shader.translated()`
        // during `HostPipeline::new`, `Stage` owns an `Arc<Shader>` keeping that
        // `OnceLock` allocation live and pinned, and `HostPipeline` is immutable
        // after construction.
        unsafe { self.translated.as_ref() }
    }
}

/// Computes the D3D12 Enhanced Barrier `SyncBefore` bitmask for a single shader
/// stage that may perform UAV writes (`0` when the stage is read-only).
fn stage_uav_write_sync(
    stage_name: &str,
    stores_buffer: bool,
    stores_image: bool,
    stores_by_address: bool,
    has_title_root_uav: bool,
    has_heap_root_uav: bool,
) -> u32 {
    if !(stores_buffer
        || stores_image
        || stores_by_address
        || has_title_root_uav
        || has_heap_root_uav)
    {
        return 0;
    }
    match stage_name {
        "compute" => D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
        "pixel" => D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32,
        // Vertex, Hull, Domain, Geometry, Amplification, and Mesh all sync under
        // VERTEX_SHADING in D3D12 Enhanced Barriers.
        "vertex" | "mesh" | "hull" | "domain" | "geometry" | "amplification" => {
            D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32
        }
        _ => D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32,
    }
}

/// Checks whether a translated DXIL pixel shader container outputs depth
/// (`SV_Depth`, `SV_DepthLessEqual`, `SV_DepthGreaterEqual`) or stencil ref
/// (`SV_StencilRef`). Returns `true` conservatively if the DXBC container or
/// its `OSG1` output signature cannot be parsed.
fn dxil_ps_writes_depth(dxil: &[u8]) -> bool {
    let Ok(container) = portside_shader::Container::parse(dxil) else {
        return true;
    };
    if let Some(psv) = container.part(portside_shader::FourCC::PSV0)
        && let Some(size_bytes) = psv.data.first_chunk::<4>()
    {
        let info_size = u32::from_le_bytes(*size_bytes) as usize;
        // PSVRuntimeInfo1+: byte 0 is PSInfo.DepthOutput, byte 24 is ShaderStage (0 = Pixel).
        if info_size >= 25
            && psv.data.len() - 4 >= info_size
            && psv.data[4 + 24] == 0
            && psv.data[4] != 0
        {
            return true;
        }
    }
    if let Some(sfi) = container.part(portside_shader::FourCC::SFI0)
        && let Some(bytes) = sfi.data.first_chunk::<8>()
        && u64::from_le_bytes(*bytes) & 0x200 != 0
    {
        // D3D_SHADER_FEATURE_STENCIL_REF (0x200): pixel shader outputs SV_StencilRef.
        return true;
    }
    let Some(osg1) = container.part(portside_shader::FourCC::OSG1) else {
        return true;
    };
    let Some(header) = osg1.data.first_chunk::<8>() else {
        return true;
    };
    let count = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
    let base = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    let Some(end) = count.checked_mul(32).and_then(|n| base.checked_add(n)) else {
        return true;
    };
    if end > osg1.data.len() {
        return true;
    }
    for row in osg1.data[base..end].as_chunks::<32>().0 {
        let sys_val = u32::from_le_bytes([row[12], row[13], row[14], row[15]]);
        // D3D_NAME_DEPTH (65), D3D_NAME_DEPTH_GREATER_EQUAL (67),
        // D3D_NAME_DEPTH_LESS_EQUAL (68), D3D_NAME_STENCIL_REF (69).
        if matches!(sys_val, 65 | 67 | 68 | 69) {
            return true;
        }
    }
    false
}

/// Computes whether a mesh pipeline's blend/depth/stencil/raster/UAV/PS state
/// is mathematically reorder-safe for cross-PSO indirect `DispatchMesh`
/// bucketing when RTV/DSV/viewport/scissor/stencil-ref match across the burst.
fn compute_reorder_safe_mesh(
    g: &GraphicsState,
    writes_uav: bool,
    has_multi_plan: bool,
    ps_writes_depth: bool,
) -> bool {
    if writes_uav || !has_multi_plan || ps_writes_depth {
        return false;
    }
    if g.rasterizer.ConservativeRaster != D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF {
        return false;
    }
    if g.blend.AlphaToCoverageEnable.as_bool() {
        return false;
    }
    let d = &g.depth;
    if !d.DepthEnable.as_bool() {
        return false;
    }
    let depth_write_monotonic = d.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL
        && !g.depth_bounds
        && matches!(
            d.DepthFunc,
            D3D12_COMPARISON_FUNC_LESS
                | D3D12_COMPARISON_FUNC_LESS_EQUAL
                | D3D12_COMPARISON_FUNC_GREATER
                | D3D12_COMPARISON_FUNC_GREATER_EQUAL
        );
    if g.targets.NumRenderTargets == 0 {
        // Case 1 — Depth-only (shadow cascades, Z-prepass): monotonic depth
        // write with stencil disabled or purely read-only (all KEEP ops).
        if !depth_write_monotonic {
            return false;
        }
        let stencil_keep_only = |face: &D3D12_DEPTH_STENCILOP_DESC| {
            face.StencilFailOp == D3D12_STENCIL_OP_KEEP
                && face.StencilDepthFailOp == D3D12_STENCIL_OP_KEEP
                && face.StencilPassOp == D3D12_STENCIL_OP_KEEP
        };
        return !d.StencilEnable.as_bool()
            || (stencil_keep_only(&d.FrontFace) && stencil_keep_only(&d.BackFace));
    }

    // Case 2 — Opaque RTV (`NumRenderTargets > 0`): blending and logic ops
    // disabled on all active render targets, monotonic depth write or
    // Z-prepass depth-equal, and stencil disabled or `ALWAYS` + `KEEP`/`REPLACE`.
    let blend = host_blend(&g.blend, &g.targets);
    let active_rts = (g.targets.NumRenderTargets as usize).min(8);
    let check_rts = if blend.IndependentBlendEnable.as_bool() {
        active_rts
    } else {
        1
    };
    if blend.RenderTarget[..check_rts]
        .iter()
        .any(|rt| rt.BlendEnable.as_bool() || rt.LogicOpEnable.as_bool())
    {
        return false;
    }
    let depth_prepass_equal = d.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ZERO
        && d.DepthFunc == D3D12_COMPARISON_FUNC_EQUAL;
    if !(depth_write_monotonic || depth_prepass_equal) {
        return false;
    }
    let stencil_opaque_safe = |face: &D3D12_DEPTH_STENCILOP_DESC| {
        face.StencilFunc == D3D12_COMPARISON_FUNC_ALWAYS
            && face.StencilFailOp == D3D12_STENCIL_OP_KEEP
            && face.StencilDepthFailOp == D3D12_STENCIL_OP_KEEP
            && matches!(
                face.StencilPassOp,
                D3D12_STENCIL_OP_KEEP | D3D12_STENCIL_OP_REPLACE
            )
    };
    !d.StencilEnable.as_bool()
        || (stencil_opaque_safe(&d.FrontFace) && stencil_opaque_safe(&d.BackFace))
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    /// Precomputed: whether this mesh pipeline's blend/depth/stencil/UAV/PS
    /// state is mathematically reorder-safe for cross-PSO indirect bucketing
    /// (`false` on compute and traditional VS graphics pipelines).
    #[allow(dead_code)]
    pub(crate) reorder_safe_mesh: bool,
    /// Precomputed: whether any stage matches the known ped/decoration bake shaders.
    pub(crate) is_bake_shader: bool,
    /// Precomputed: whether this pipeline belongs to the ray-tracing structure
    /// builder (`XboxBvhBuilder.dll`, matching [`super::is_builder`]).
    #[allow(dead_code)]
    pub(crate) is_builder: bool,
    /// Precomputed: which of the builder's programs that unpack a packed
    /// structure it is, if one ([`super::unpacker`]).
    pub(crate) unpacker: crate::memory::Unpack,
    /// Precomputed: `is_builder && PORTSIDE_BVH_QUARANTINE=1`, matching
    /// [`super::builder_quarantined`] without re-checking the title pipeline or env.
    #[allow(dead_code)]
    pub(crate) is_quarantined: bool,
    /// Precomputed D3D12 Enhanced Barrier `SyncBefore` bitmask of shader stages
    /// in this pipeline that may perform UAV writes (`0` if read-only).
    pub(crate) uav_write_sync: u32,
    /// Precomputed: whether executing this pipeline may write any UAV
    /// (`uav_write_sync != 0`).
    #[allow(dead_code)]
    pub(crate) writes_uav: bool,
    /// Precomputed: whether any stage needs a bound view heap (`root_uavs`,
    /// `root_srvs`, or `heap_root_views` non-empty).
    #[allow(dead_code)]
    pub(crate) needs_view_heap: bool,
    /// Precomputed: whether any stage can store to buffers (`Translated::stores`).
    #[allow(dead_code)]
    pub(crate) stores_buffer: bool,
    /// Precomputed: whether `inputs` contains any per-vertex input element.
    #[allow(dead_code)]
    pub(crate) has_per_vertex_inputs: bool,
    /// Precomputed ambient stand-in role of the first stage, if any.
    #[allow(dead_code)]
    pub(crate) ambient_role: Option<crate::ambient::Role>,
    /// Precomputed raw COM pointer address of `pso` (`pso.as_raw() as usize`).
    #[allow(dead_code)]
    pub(crate) pso_raw: usize,
    /// Precomputed raw COM pointer address of `root` (`root.as_raw() as usize`).
    #[allow(dead_code)]
    pub(crate) root_raw: usize,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// Static layout and cached signatures for multi-arg `ExecuteIndirect` merging.
    pub(crate) multi_plan: Option<MultiPlan>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`portside_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no host pipeline: {reason} (logged once)");
    }
    None
}

impl HostPipeline {
    /// Precomputed UAV write flag (`uav_write_sync != 0`), zero-cost in hot draw paths.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn writes_uav(&self) -> bool {
        self.writes_uav
    }

    /// Precomputed D3D12 Enhanced Barrier `SyncBefore` mask of UAV-writing stages.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn uav_write_sync(&self) -> u32 {
        self.uav_write_sync
    }

    /// Precomputed structure-builder membership (matches `crate::pipeline::is_builder`).
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn is_builder(&self) -> bool {
        self.is_builder
    }

    /// Precomputed builder quarantine flag (matches `crate::pipeline::builder_quarantined`).
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn is_quarantined(&self) -> bool {
        self.is_quarantined
    }

    /// Precomputed decoration/ped bake shader check.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn is_bake_shader(&self) -> bool {
        self.is_bake_shader
    }

    /// Precomputed raw COM pointer of `self.pso`.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn pso_raw(&self) -> usize {
        self.pso_raw
    }

    /// Precomputed raw COM pointer of `self.root`.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn root_raw(&self) -> usize {
        self.root_raw
    }

    /// Precomputed view-heap requirement across all stages.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn needs_view_heap(&self) -> bool {
        self.needs_view_heap
    }

    /// Precomputed buffer-store flag across all stages.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn stores_buffer(&self) -> bool {
        self.stores_buffer
    }

    /// Precomputed check for any per-vertex input element.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn has_per_vertex_inputs(&self) -> bool {
        self.has_per_vertex_inputs
    }

    /// Precomputed ambient stand-in role of stage 0.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn ambient_role(&self) -> Option<crate::ambient::Role> {
        self.ambient_role
    }

    /// Precomputed reorder-safety flag for cross-PSO indirect `DispatchMesh`
    /// bucketing (`false` for compute and traditional VS graphics pipelines).
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn reorder_safe_mesh(&self) -> bool {
        self.reorder_safe_mesh
    }

    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        // For the report when the host device is removed: what this thread
        // has in the library from here on.
        let label = format!("{shaders:?}");
        super::library::label(label.clone());
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL)));
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        for (s, _) in &stages {
            s.translated()?;
        }
        let host = host()?;

        static ANISO_POINT_MIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let aniso_point_mip_supported = *ANISO_POINT_MIP.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
            // SAFETY: the feature query writes the structure of the given size.
            // Older runtimes may not recognize OPTIONS19; that means no support.
            unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS19,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            }
            .is_ok()
                && options.AnisoFilterWithPointMipSupported.as_bool()
        });

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        // Stack-resident descriptor ranges (eliminates per-range `Box` heap
        // allocations in the common <=32-range case; fixed up after mutations).
        const INLINE_RANGES: usize = 32;
        let mut inline_ranges = [D3D12_DESCRIPTOR_RANGE1::default(); INLINE_RANGES];
        let mut inline_fixups = [(0usize, 0usize); INLINE_RANGES];
        let mut inline_range_count = 0usize;
        let mut overflow_ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut samplers = Vec::new();
        let mut raw_samplers = Vec::new();
        let mut bound = Vec::with_capacity(stages.len());
        let bounded = bounded_root_srvs();
        for &(shader, visibility) in &stages {
            let translated = shader.translated()?;
            let translated_ptr = NonNull::from(translated);
            let t = &translated.host;
            let mut stage = Stage {
                shader: shader.clone(),
                user_data: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_srvs_biased: Vec::new(),
                root_uavs: Vec::new(),
                heap_root_views: Vec::new(),
                uses_memory: t.root_srvs.contains(&portside_shader::emit::SLOT_MEMORY),
                translated: translated_ptr,
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    // Ours, not the title's, stay root descriptors: the
                    // table of strides, the directory of title memory by
                    // address and its fault notes.
                    let ours = if uav {
                        slot == portside_shader::emit::SLOT_FAULTS
                    } else {
                        slot == portside_shader::emit::SLOT_STRIDES
                            || slot == portside_shader::emit::SLOT_TABLE_STRIDES
                            || slot == portside_shader::emit::SLOT_MEMORY
                    };
                    if (uav || kind == D3D12_ROOT_PARAMETER_TYPE_SRV) && !ours && bounded {
                        // A one-view table: the view's size bounds the
                        // reads (and a root UAV's writes), which a root
                        // descriptor leaves unbounded.
                        // (Our own table of strides stays a descriptor.)
                        // For title 1-view SRV tables (`!uav && !ours`),
                        // `State::synced()` invalidates `root_cache` on every
                        // barrier so the descriptor table is re-set after any
                        // GPU write, making `DATA_STATIC_WHILE_SET_AT_EXECUTE`
                        // 100% D3D12 spec-compliant while restoring hardware
                        // constant/read-only L1 caching on NVIDIA Ada.
                        // UAV tables remain volatile.
                        let range_flags = if uav {
                            D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                        } else {
                            D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_STATIC_KEEPING_BUFFER_BOUNDS_CHECKS
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                        };
                        let range_desc = D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: range_flags,
                            OffsetInDescriptorsFromTableStart: 0,
                        };
                        let param_idx = params.len();
                        let range: *const D3D12_DESCRIPTOR_RANGE1 =
                            if inline_range_count < INLINE_RANGES {
                                let r_idx = inline_range_count;
                                inline_ranges[r_idx] = range_desc;
                                inline_fixups[r_idx] = (param_idx, r_idx);
                                inline_range_count += 1;
                                std::ptr::null()
                            } else {
                                overflow_ranges.push(Box::new(range_desc));
                                &**overflow_ranges.last()?
                            };
                        out.push((slot, param_idx as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                // Root UAVs and our CPU-mutated tables
                                // (`SLOT_STRIDES`, `SLOT_TABLE_STRIDES`,
                                // `SLOT_MEMORY`) MUST stay `DATA_VOLATILE`.
                                // Title read-only root CBVs/SRVs are static
                                // while set at execute because `State::synced()`
                                // re-binds root descriptors after every barrier,
                                // unlocking NVIDIA Ada LDC/read-only L1 caching.
                                Flags: if uav || ours {
                                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                                } else {
                                    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                                },
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            stage.root_srvs_biased = stage
                .root_srvs
                .iter()
                .map(|&(slot, _)| {
                    t.user_data.iter().any(|u| {
                        u.slot == slot
                            && u.root
                                == portside_shader::RootType::Other(
                                    portside_shader::emit::USER_VIEW_BIAS,
                                )
                    })
                })
                .collect();
            for u in &t.user_data {
                let is_uav = match u.root {
                    portside_shader::RootType::Other(USER_ROOT_SRV) => false,
                    portside_shader::RootType::Other(USER_ROOT_UAV) => true,
                    _ => continue,
                };
                let biased = is_uav
                    || t.user_data.iter().any(|b| {
                        b.slot == u.slot
                            && b.root
                                == portside_shader::RootType::Other(
                                    portside_shader::emit::USER_VIEW_BIAS,
                                )
                    });
                if !stage
                    .heap_root_views
                    .iter()
                    .any(|&(s, uav, _)| s == u.slot && uav == is_uav)
                {
                    stage.heap_root_views.push((u.slot, is_uav, biased));
                }
            }
            super::samplers::know(&t.static_samplers);
            raw_samplers.extend_from_slice(&t.static_samplers);
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter_for_host(aniso_point_mip_supported) as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        for &(param_idx, range_idx) in &inline_fixups[..inline_range_count] {
            params[param_idx].Anonymous.DescriptorTable.pDescriptorRanges =
                &inline_ranges[range_idx];
        }
        let access = RootAccess {
            compute: compute.is_some(),
            mesh: mesh.is_some(),
            has_ia: compute.is_none() && mesh.is_none() && g.is_none_or(|g| !g.inputs.is_empty()),
            has_gs: compute.is_none() && mesh.is_none() && g.is_some_and(|g| g.topology.0 == RECTANGLES),
            has_ps: compute.is_none() && find("pixel").is_some(),
            mesh_tier: host.mesh_shaders(),
        };
        let (root, root_blob) = match root_signature(&host.device, &params, &samplers, access) {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature refused");
                return None;
            }
        };
        let root_raw = root.as_raw() as usize;
        // When every static sampler was primed at device startup (before Streamline/
        // internal root signatures), its NVIDIA driver table slot is fixed across
        // runs and hashed into the library key; only unprimed or unordered static
        // samplers skip the library.
        let sampler_slots = if samplers.is_empty() {
            Some(Vec::new())
        } else {
            super::samplers::slot_indices(&raw_samplers)
        };
        let _samplers = super::library::with_static_samplers(!samplers.is_empty() && sampler_slots.is_none());
        let code = |i: usize| {
            bound.get(i).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |stage| {
                    let dxil = &stage.translated().host.dxil;
                    D3D12_SHADER_BYTECODE {
                        pShaderBytecode: dxil.as_ptr().cast(),
                        BytecodeLength: dxil.len(),
                    }
                },
            )
        };
        let is_bake_shader = bound
            .iter()
            .any(|s| crate::draw::is_bake_shader_hash(s.shader.hash.as_str()));
        let is_builder = compute.is_some() && super::of_builder(shaders);
        let unpacker = if is_builder { super::unpacker(shaders) } else { crate::memory::Unpack::No };
        let is_quarantined = is_builder && bvh_quarantine_on();
        let needs_view_heap = bound.iter().any(|s| {
            !s.root_uavs.is_empty() || !s.root_srvs.is_empty() || !s.heap_root_views.is_empty()
        });
        let stores_buffer = bound.iter().any(|s| s.translated().stores);
        let ambient_role = bound.first().and_then(|s| s.shader.ambient);
        let uav_write_sync: u32 = bound.iter().fold(0u32, |mask, stage| {
            let t = stage.translated();
            let has_title_root_uav = stage
                .root_uavs
                .iter()
                .any(|&(slot, _)| slot != portside_shader::emit::SLOT_FAULTS);
            let has_heap_root_uav = stage.heap_root_views.iter().any(|&(_, is_uav, _)| is_uav);
            mask | stage_uav_write_sync(
                stage.shader.stage,
                t.stores,
                t.stores_image,
                t.stores_by_address,
                has_title_root_uav,
                has_heap_root_uav,
            )
        });
        let writes_uav = uav_write_sync != 0;
        let multi_plan = MultiPlan::build(&bound);
        if compute.is_some() {
            let cs = code(0);
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: cs,
                Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
                ..Default::default()
            };
            let name = super::library::name_with_samplers(
                "compute",
                &root_blob,
                &[code_bytes(&cs)],
                &[],
                sampler_slots.as_deref(),
            );
            let made = super::library::pipeline(
                &name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateComputePipelineState(&desc) },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            let pso_raw = pso.as_raw() as usize;
            tracing::info!(?shaders, "host pipeline");
            crate::host::name(&pso, || label.clone());
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                reorder_safe_mesh: false,
                is_bake_shader,
                is_builder,
                unpacker,
                is_quarantined,
                uav_write_sync,
                writes_uav,
                needs_view_heap,
                stores_buffer,
                has_per_vertex_inputs: false,
                ambient_role,
                pso_raw,
                root_raw,
                pso,
                root,
                stages: bound,
                multi_plan,
                name: label,
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "a pipeline enables the depth bounds test, which the host GPU does not support: its draws pass at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        let state = g.state_digest();
        if mesh.is_some() {
            // "triangles": the stream names its topology since it did not
            // load from the library without one (see `mesh_pipeline`); a
            // new name keeps such entries, stored before, from being
            // looked up again.
            let (ms, ps) = (code(0), code(1));
            let name = super::library::name_with_samplers(
                "mesh triangles",
                &root_blob,
                &[code_bytes(&ms), code_bytes(&ps)],
                &state,
                sampler_slots.as_deref(),
            );
            let pso = match mesh_pipeline(&host.device, &root, ms, ps, g, depth_bounds, &name) {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            let pso_raw = pso.as_raw() as usize;
            let ps_writes_depth = bound
                .iter()
                .find(|s| s.shader.stage == "pixel")
                .is_some_and(|s| dxil_ps_writes_depth(&s.translated().host.dxil));
            let reorder_safe_mesh = compute_reorder_safe_mesh(
                g,
                writes_uav,
                multi_plan.is_some(),
                ps_writes_depth,
            );
            let state_text = g.state_text(depth_bounds);
            tracing::info!(?shaders, reorder_safe_mesh, "host mesh pipeline");
            crate::host::name(&pso, || label.clone());
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                reorder_safe_mesh,
                is_bake_shader,
                is_builder,
                unpacker,
                is_quarantined,
                uav_write_sync,
                writes_uav,
                needs_view_heap,
                stores_buffer,
                has_per_vertex_inputs: false,
                ambient_role,
                pso_raw,
                root_raw,
                pso,
                root,
                stages: bound,
                multi_plan,
                name: label,
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: state_text,
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let ps = bound.get(1).map(|s| s.translated());
            let vs = &bound[0].translated().host.dxil;
            match portside_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "no rectangle geometry stage"),
            }
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own in the
        // library; the others keep theirs.
        let (vs_code, ps_code) = (desc.VS, desc.PS);
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::library::name_with_samplers(
                "graphics rectangles",
                &root_blob,
                &[code_bytes(&vs_code), code_bytes(&ps_code), &gs[..]],
                &state,
                sampler_slots.as_deref(),
            ),
            None => super::library::name_with_samplers(
                "graphics",
                &root_blob,
                &[code_bytes(&vs_code), code_bytes(&ps_code)],
                &state,
                sampler_slots.as_deref(),
            ),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::library::pipeline(
                name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadGraphicsPipeline(name, desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateGraphicsPipelineState(desc) },
            )
        };
        let mut made = make(&desc, &name(rect_gs.as_ref()));
        if made.is_err() && rect_gs.is_some() {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(?shaders, "host pipeline refused with the rectangle geometry stage");
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            made = make(&desc, &name(None));
        }
        let pso = match made {
            Ok(pso) => pso,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                host.log_messages();
                return None;
            }
        };
        let pso_raw = pso.as_raw() as usize;
        tracing::info!(?shaders, "host pipeline");
        crate::host::name(&pso, || label.clone());
        tracing::debug!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host graphics state"
        );
        let inputs = g.elements();
        let has_per_vertex_inputs = inputs.iter().any(|e| !e.per_instance);
        let state_text = g.state_text(depth_bounds);
        Some(HostPipeline {
            compute: false,
            mesh: false,
            reorder_safe_mesh: false,
            is_bake_shader,
            is_builder,
            unpacker,
            is_quarantined,
            uav_write_sync,
            writes_uav,
            needs_view_heap,
            stores_buffer,
            has_per_vertex_inputs,
            ambient_role,
            pso_raw,
            root_raw,
            pso,
            root,
            stages: bound,
            multi_plan,
            name: label,
            slots: g.slots(),
            inputs,
            rects: rect_gs.is_some(),
            state: state_text,
        })
    }

    /// Borrowed cached multi-argument `ID3D12CommandSignature` for `kind`
    /// without COM `AddRef`/`Release` overhead on hot hits.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn multi_signature_ref(&self, kind: u32) -> Option<&ID3D12CommandSignature> {
        let plan = self.multi_plan.as_ref()?;
        let slot = match (self.compute, self.mesh, kind) {
            (true, false, 2) => 0,
            (false, true, 10) => 0,
            (false, false, 0) => 0,
            (false, false, 1) => 1,
            _ => return None,
        };
        if let Some(cached) = plan.sigs[slot].get() {
            return cached.as_ref();
        }
        self.init_multi_signature(plan, slot, kind)
    }

    #[cold]
    #[inline(never)]
    fn init_multi_signature<'a>(
        &self,
        plan: &'a MultiPlan,
        slot: usize,
        kind: u32,
    ) -> Option<&'a ID3D12CommandSignature> {
        plan.sigs[slot]
            .get_or_init(|| {
                let stride = plan.stride(kind)?;
                let device = &host()?.device;
                create_multi_signature(device, &self.root, &plan.args, kind, stride)
            })
            .as_ref()
    }

    /// Cached multi-argument `ID3D12CommandSignature` for `kind`, bound to `&self.root`.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn multi_signature(&self, kind: u32) -> Option<ID3D12CommandSignature> {
        self.multi_signature_ref(kind).cloned()
    }
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::library::pipeline(
        name,
        // SAFETY: the stream holds whole subobjects pointing at live data.
        |library, name| unsafe { library.LoadPipeline(name, &desc) },
        // SAFETY: as above.
        || unsafe { device.CreatePipelineState(&desc) },
    )
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name)
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name)
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader: without it the pipeline library refuses to load a stored
/// pipeline with the very stream it was made from (`E_INVALIDARG`; debug
/// layer message 972, "does not match the one used to create the PSO"), so
/// every mesh pipeline was compiled again, and its store then refused (970,
/// "already exists"). The translation makes triangle mesh shaders only
/// (`mesh_prologue` refuses others), and the debug layer wants the two to
/// agree (1323).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name)
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name)
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

/// The bytes of shader code (none for an absent stage), zero-copy.
fn code_bytes(code: &D3D12_SHADER_BYTECODE) -> &[u8] {
    if code.pShaderBytecode.is_null() || code.BytecodeLength == 0 {
        return &[];
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }
}

#[derive(Clone, Copy)]
struct RootAccess {
    compute: bool,
    mesh: bool,
    has_ia: bool,
    has_gs: bool,
    has_ps: bool,
    mesh_tier: bool,
}

fn root_signature_flags(access: RootAccess) -> D3D12_ROOT_SIGNATURE_FLAGS {
    let mut flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
    if access.compute {
        return flags;
    }
    if !access.mesh && access.has_ia {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    }
    flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS;
    if !access.has_gs {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS;
    }
    if !access.has_ps {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS;
    }
    if access.mesh {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS;
        if access.mesh_tier {
            flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS;
        }
    } else if access.mesh_tier {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS;
    }
    flags
}

/// Free-threaded cache wrapper for immutable D3D12 root signatures.
struct CachedRootSig(ID3D12RootSignature);
// SAFETY: `ID3D12RootSignature` is immutable and free-threaded.
unsafe impl Send for CachedRootSig {}
// SAFETY: as above.
unsafe impl Sync for CachedRootSig {}

/// Fast non-cryptographic hasher for `(device_raw, blake3_digest)` root
/// signature cache keys: the 32-byte digest is already uniformly distributed
/// by BLAKE3, so mixing `device_raw` with the first 8 digest bytes avoids
/// SipHash overhead on every lookup.
#[derive(Default)]
struct RootSigHash(u64);

impl std::hash::Hasher for RootSigHash {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if let Some(head) = bytes.first_chunk::<8>() {
            let w = u64::from_le_bytes(*head);
            self.0 = (self.0 ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        } else {
            for &b in bytes {
                self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0 ^ i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type RootSigCache = std::collections::HashMap<
    (usize, [u8; 32]),
    CachedRootSig,
    std::hash::BuildHasherDefault<RootSigHash>,
>;

/// Process-wide read-mostly root signature deduplication cache keyed by
/// `(device_raw, blake3(serialized_root_signature_blob))`. Uses `RwLock` +
/// [`RootSigHash`] so concurrent pipeline workers hit cached signatures
/// without serializing on a mutex or running SipHash.
static ROOT_SIGS: std::sync::LazyLock<std::sync::RwLock<RootSigCache>> =
    std::sync::LazyLock::new(|| std::sync::RwLock::new(std::collections::HashMap::default()));

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    access: RootAccess,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: root_signature_flags(access),
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    let bytes = unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
            .to_vec()
    };
    let key = (device.as_raw() as usize, *blake3::hash(&bytes).as_bytes());
    {
        let cache = ROOT_SIGS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = cache.get(&key) {
            return Ok((cached.0.clone(), bytes));
        }
    }
    // SAFETY: `bytes` is a freshly serialized versioned root signature blob.
    let created: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &bytes)? };
    let mut cache = ROOT_SIGS.write().unwrap_or_else(|e| e.into_inner());
    let root = cache
        .entry(key)
        .or_insert_with(|| CachedRootSig(created))
        .0
        .clone();
    Ok((root, bytes))
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;

    /// A triangle mesh shader of our own and a pixel shader for it.
    const MS: &str = "struct V { float4 p : SV_Position; };
        [outputtopology(\"triangle\")] [numthreads(1, 1, 1)]
        void main(out vertices V v[3], out indices uint3 t[1]) {
            SetMeshOutputCounts(3, 1);
            v[0].p = float4(0, 0, 0, 1);
            v[1].p = float4(1, 0, 0, 1);
            v[2].p = float4(0, 1, 0, 1);
            t[0] = uint3(0, 1, 2);
        }";
    const PS: &str = "float4 main() : SV_Target { return 1; }";

    /// The PC `dxc.exe` (`PORTSIDE_PC_DXC`, else the newest Windows SDK's).
    fn dxc() -> Option<PathBuf> {
        let dxc = match std::env::var_os("PORTSIDE_PC_DXC") {
            Some(p) => PathBuf::from(p),
            None => portside_shader::emit::validator::Validator::default_path()?
                .with_file_name("dxc.exe"),
        };
        dxc.exists().then_some(dxc)
    }

    fn compile(dxc: &Path, dir: &Path, src: &str, profile: &str) -> Vec<u8> {
        let (hlsl, out) = (
            dir.join(format!("{profile}.hlsl")),
            dir.join(format!("{profile}.dxil")),
        );
        std::fs::write(&hlsl, src).unwrap();
        let status = std::process::Command::new(dxc)
            .args(["-nologo", "-T", profile, "-E", "main", "-Fo"])
            .arg(&out)
            .arg(&hlsl)
            .status()
            .unwrap();
        assert!(status.success(), "dxc failed for {profile}");
        std::fs::read(out).unwrap()
    }

    fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        }
    }

    /// A mesh pipeline made once is loaded from the library the next time,
    /// not compiled again (a stream without a topology never loads).
    #[test]
    fn a_mesh_pipeline_loads_from_the_library() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        if !host.mesh_shaders() {
            eprintln!("no host mesh shader support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let ms = compile(&dxc, dir.path(), MS, "ms_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(
            &host.device,
            &[],
            &[],
            RootAccess {
                compute: false,
                mesh: true,
                has_ia: false,
                has_gs: false,
                has_ps: true,
                mesh_tier: host.mesh_shaders(),
            },
        )
        .unwrap();
        let mut g = GraphicsState::default();
        // This pipeline has only a color target, with no depth buffer.
        g.depth.DepthEnable = false.into();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let name = super::super::library::name("mesh test", &root_blob, &[&ms, &ps], &g.describe());
        mesh_pipeline(&host.device, &root, code(&ms), code(&ps), &g, false, &name).expect("made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        mesh_pipeline(&host.device, &root, code(&ms), code(&ps), &g, false, &name).expect("made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the mesh pipeline was compiled again instead of loaded from the library"
        );
    }

    fn targets(formats: &[DXGI_FORMAT]) -> D3D12_RT_FORMAT_ARRAY {
        let mut t = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: formats.len() as u32,
            ..Default::default()
        };
        t.RTFormats[..formats.len()].copy_from_slice(formats);
        t
    }

    fn blending(independent: bool) -> D3D12_BLEND_DESC {
        let mut b = GraphicsState::default().blend;
        b.IndependentBlendEnable = independent.into();
        for t in &mut b.RenderTarget {
            t.BlendEnable = true.into();
            t.SrcBlend = D3D12_BLEND_SRC_ALPHA;
            t.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        }
        b
    }

    #[test]
    fn integer_targets_do_not_blend() {
        let t = targets(&[
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R8_UINT,
        ]);
        for independent in [false, true] {
            let host = host_blend(&blending(independent), &t);
            assert!(host.IndependentBlendEnable.as_bool());
            assert!(host.RenderTarget[0].BlendEnable.as_bool());
            assert!(host.RenderTarget[1].BlendEnable.as_bool());
            assert!(!host.RenderTarget[2].BlendEnable.as_bool());
            // The rest of the target's state is the title's.
            assert_eq!(host.RenderTarget[2].SrcBlend, D3D12_BLEND_SRC_ALPHA);
            assert_eq!(host.RenderTarget[0].DestBlend, D3D12_BLEND_INV_SRC_ALPHA);
        }
    }

    #[test]
    fn blend_states_without_integer_blending_are_kept() {
        // No integer target.
        let b = blending(false);
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R11G11B10_FLOAT]);
        assert_eq!(host_blend(&b, &t), b);
        // An integer target that does not blend.
        let mut b = blending(true);
        b.RenderTarget[1].BlendEnable = false.into();
        let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT]);
        assert_eq!(host_blend(&b, &t), b);
        // Integer formats past the targets in use.
        let mut t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM]);
        t.RTFormats[1] = DXGI_FORMAT_R8_UINT;
        assert_eq!(host_blend(&blending(false), &t), blending(false));
    }

    const VS: &str = "float4 main(uint i : SV_VertexID) : SV_Position {
        float2 p = float2((i << 1) & 2, i & 2);
        return float4(p * 2.0 - 1.0, 0.5, 1.0);
    }";

    /// A graphics pipeline with `DepthBoundsTestEnable` loads back from the
    /// pipeline library and culls or passes fragments according to
    /// `OMSetDepthBounds` (including across a command-list cut).
    #[test]
    fn depth_bounds_pipeline_loads_and_filters_draws() {
        let Some(host) = host() else {
            return;
        };
        if !host.depth_bounds() {
            eprintln!("no host depth bounds support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let vs = compile(&dxc, dir.path(), VS, "vs_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(
            &host.device,
            &[],
            &[],
            RootAccess {
                compute: false,
                mesh: false,
                has_ia: false,
                has_gs: false,
                has_ps: true,
                mesh_tier: host.mesh_shaders(),
            },
        )
        .unwrap();

        let mut g = GraphicsState::default();
        // Subobject 21 (`DEPTH_STENCIL1`) with `DepthBoundsTestEnable = true`,
        // depth test itself off so only depth bounds gates the draw.
        #[repr(C, align(8))]
        struct Sub21(u32, D3D12_DEPTH_STENCIL_DESC1);
        let sub = Sub21(
            21,
            D3D12_DEPTH_STENCIL_DESC1 {
                DepthEnable: false.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                DepthBoundsTestEnable: true.into(),
                ..Default::default()
            },
        );
        // SAFETY: `sub` is a complete subobject 21.
        unsafe { g.read(21, (&raw const sub).cast()) };
        assert!(g.depth_bounds);
        assert!(g.describe().contains("depth-bounds"));
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;

        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: borrowed pointer, never released by the descriptor.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(&vs),
            PS: code(&ps),
            BlendState: g.blend,
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            IBStripCutValue: g.strip_cut,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        let name = super::super::library::name(
            "graphics depth-bounds test",
            &root_blob,
            &[&vs, &ps],
            &g.describe(),
        );
        let pso = graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the depth-bounds pipeline was compiled again instead of loaded from the library"
        );

        // Execute two draws against a depth buffer cleared to 0.5:
        // 1) bounds [0.6, 1.0] -> rejected (target stays 0)
        // 2) bounds [0.4, 0.6] replayed onto a fresh HostList -> passes (target becomes 255)
        let make_tex = |format, flags, state, clear: D3D12_CLEAR_VALUE| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: flags,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid heap and resource descriptions.
            unsafe {
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, state, Some(&clear), &mut out)
                    .unwrap();
            }
            out.unwrap()
        };
        let color = make_tex(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
            },
        );
        let depth = make_tex(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_D32_FLOAT,
                Anonymous: D3D12_CLEAR_VALUE_0 {
                    DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                        Depth: 0.5,
                        Stencil: 0,
                    },
                },
            },
        );
        let readback = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid readback buffer description.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &rd,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut out,
                    )
                    .unwrap();
            }
            out.unwrap()
        };

        let run_draw = |min: f32, max: f32| -> u8 {
            let mut state = crate::draw::State::default();
            let first_list = host.new_list().unwrap();
            state.set_depth_bounds(&first_list, min, max);
            first_list.close();
            // Replay onto a second host list, exercising `State::replay`.
            let list = host.new_list().unwrap();
            state.replay(&list);
            let rtv = host.rtv(Some(&color), None);
            let dsv = host.dsv(&depth, None);
            let vp = D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            let rect = windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            };
            // SAFETY: open command list, live resources and views.
            unsafe {
                list.list.ClearRenderTargetView(rtv, &[0.0; 4], None);
                list.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.5, 0, None);
                list.list.OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
                list.list.RSSetViewports(&[vp]);
                list.list.RSSetScissorRects(&[rect]);
                list.list.SetGraphicsRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list
                    .IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.list.DrawInstanced(3, 1, 0, 0);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 4,
                                Height: 4,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&color),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
            }
            list.close();
            host.execute(&[&list]);
            let mut ptr = std::ptr::null_mut();
            // SAFETY: `execute` waited for the GPU; readback holds 1024 bytes.
            unsafe {
                readback.Map(0, None, Some(&mut ptr)).unwrap();
                let pixel = *ptr.cast::<u8>();
                readback.Unmap(0, None);
                pixel
            }
        };

        assert_eq!(run_draw(0.6, 1.0), 0, "depth 0.5 outside [0.6, 1.0] must be rejected");
        assert_eq!(run_draw(0.4, 0.6), 255, "depth 0.5 inside [0.4, 0.6] must pass");
    }

    fn element(format: DXGI_FORMAT, offset: u32) -> D3D12_INPUT_ELEMENT_DESC {
        D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(c"TEXCOORD".as_ptr().cast()),
            SemanticIndex: 0,
            Format: format,
            InputSlot: 0,
            AlignedByteOffset: offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }
    }

    fn offsets(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Vec<u32> {
        let state = GraphicsState {
            inputs: inputs.to_vec(),
            ..GraphicsState::default()
        };
        state.elements().iter().map(|e| e.offset).collect()
    }

    /// An appended element after one of 1 or 2 bytes started right after
    /// it; D3D12 aligns it to min(4, its size), so the rectangle expansion
    /// read its vertices from the wrong bytes.
    #[test]
    fn appended_elements_are_aligned() {
        const APPEND: u32 = D3D12_APPEND_ALIGNED_ELEMENT;
        // RG8 (2 bytes) then RG32 float: 4, not 2.
        let a = [
            element(DXGI_FORMAT_R8G8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&a), [0, 4]);
        // R8 then R16 float: 2, not 1; then R8 packs right after it.
        let b = [
            element(DXGI_FORMAT_R8_UNORM, 0),
            element(DXGI_FORMAT_R16_FLOAT, APPEND),
            element(DXGI_FORMAT_R8_UNORM, APPEND),
        ];
        assert_eq!(offsets(&b), [0, 2, 4]);
        // Already aligned layouts are unchanged.
        let c = [
            element(DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
            element(DXGI_FORMAT_R32G32B32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&c), [0, 4, 12]);
    }

    /// An explicit offset near 4 GiB overflowed the next appended offset
    /// (a panic in debug builds).
    #[test]
    fn a_huge_explicit_offset_does_not_overflow() {
        let inputs = [
            element(DXGI_FORMAT_R32G32B32A32_FLOAT, u32::MAX - 8),
            element(DXGI_FORMAT_R32_FLOAT, D3D12_APPEND_ALIGNED_ELEMENT),
        ];
        let _ = offsets(&inputs);
    }

    #[test]
    fn root_signature_flags_deny_unused_stages() {
        let has = |f: D3D12_ROOT_SIGNATURE_FLAGS, bit: D3D12_ROOT_SIGNATURE_FLAGS| (f.0 & bit.0) != 0;

        let cs = root_signature_flags(RootAccess {
            compute: true,
            mesh: false,
            has_ia: false,
            has_gs: false,
            has_ps: false,
            mesh_tier: true,
        });
        assert!(!has(cs, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT));
        assert!(has(cs, D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED));

        let ms = root_signature_flags(RootAccess {
            compute: false,
            mesh: true,
            has_ia: false,
            has_gs: false,
            has_ps: true,
            mesh_tier: true,
        });
        assert!(!has(ms, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT));
        assert!(has(ms, D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS));
        assert!(has(ms, D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS));
        assert!(has(ms, D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS));
        assert!(has(ms, D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS));
        assert!(has(ms, D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS));
        assert!(!has(ms, D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS));
        assert!(!has(ms, D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS));

        let vs_gs = root_signature_flags(RootAccess {
            compute: false,
            mesh: false,
            has_ia: true,
            has_gs: true,
            has_ps: false,
            mesh_tier: true,
        });
        assert!(has(vs_gs, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT));
        assert!(has(vs_gs, D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS));
        assert!(has(vs_gs, D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS));
        assert!(!has(vs_gs, D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS));
        assert!(has(vs_gs, D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS));
        assert!(has(vs_gs, D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS));
        assert!(has(vs_gs, D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS));
    }

    #[test]
    fn multi_plan_build_layout_and_strides() {
        use portside_shader::emit::{SLOT_FAULTS, SLOT_STRIDES, SLOT_TABLE_STRIDES};

        // 2-stage pipeline (MS + PS) under bounded_root_srvs() == true:
        // MS: param 0 = 4 user_data dwords, param 1 = CBV slot 2, param 2 = SRV slot 5, param 3 = SLOT_STRIDES
        // PS: param 4 = 8 user_data dwords, param 5 = CBV slot 3, param 6 = SRV slot 5 (dup), param 7 = UAV slot 1, param 8 = SLOT_FAULTS
        let stages = [
            StageLayout {
                uses_memory: false,
                user_data: Some((0, 4)),
                root_cbvs: &[(2, 1)],
                root_srvs: &[(5, 2), (SLOT_STRIDES, 3)],
                root_srvs_biased: &[true, false],
                root_uavs: &[],
            },
            StageLayout {
                uses_memory: false,
                user_data: Some((4, 8)),
                root_cbvs: &[(3, 5)],
                root_srvs: &[(5, 6), (SLOT_TABLE_STRIDES, 7)],
                root_srvs_biased: &[false, false],
                root_uavs: &[(1, 8), (SLOT_FAULTS, 9)],
            },
        ];

        // Bounded mode: SRVs/UAVs go into sorted, deduped `tabled_views` (excluding internal slots).
        let bounded = MultiPlan::build_with(&stages, true).expect("valid bounded plan");
        assert_eq!(bounded.payload_dwords, 4 + 2 + 8 + 2);
        assert_eq!(bounded.tabled_views, vec![1, 5]);
        assert_eq!(
            bounded.args,
            vec![
                MultiArg::UserData { stage: 0, param: 0, dwords: 4 },
                MultiArg::RootCbv { slot: 2, param: 1 },
                MultiArg::UserData { stage: 1, param: 4, dwords: 8 },
                MultiArg::RootCbv { slot: 3, param: 5 },
            ]
        );
        // Strictly ascending RootParameterIndex order.
        let params: Vec<u32> = bounded
            .args
            .iter()
            .map(|a| match *a {
                MultiArg::UserData { param, .. }
                | MultiArg::RootCbv { param, .. }
                | MultiArg::RootSrv { param, .. }
                | MultiArg::RootUav { param, .. } => param,
            })
            .collect();
        assert!(params.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(bounded.stride(0), Some(16 * 4 + 16));
        assert_eq!(bounded.stride(1), Some(16 * 4 + 20));
        assert_eq!(bounded.stride(2), Some(16 * 4 + 12));
        assert_eq!(bounded.stride(10), Some(16 * 4 + 12));
        assert_eq!(bounded.stride(3), None);

        // Direct mode (`PORTSIDE_ROOT_SRV_DIRECT=1`): SRVs/UAVs become MultiArg entries.
        let direct = MultiPlan::build_with(&stages, false).expect("valid direct plan");
        assert!(direct.tabled_views.is_empty());
        assert_eq!(direct.payload_dwords, 16 + 2 + 2 + 2);
        assert_eq!(
            direct.args,
            vec![
                MultiArg::UserData { stage: 0, param: 0, dwords: 4 },
                MultiArg::RootCbv { slot: 2, param: 1 },
                MultiArg::RootSrv { slot: 5, param: 2, biased: true },
                MultiArg::UserData { stage: 1, param: 4, dwords: 8 },
                MultiArg::RootCbv { slot: 3, param: 5 },
                MultiArg::RootSrv { slot: 5, param: 6, biased: false },
                MultiArg::RootUav { stage: 1, slot: 1, param: 8 },
            ]
        );

        // Pipelines using SLOT_MEMORY, 0 payload dwords, or >64 dwords return None.
        let mem = [StageLayout {
            uses_memory: true,
            user_data: Some((0, 4)),
            root_cbvs: &[],
            root_srvs: &[],
            root_srvs_biased: &[],
            root_uavs: &[],
        }];
        assert!(MultiPlan::build_with(&mem, true).is_none());

        let empty = [StageLayout {
            uses_memory: false,
            user_data: None,
            root_cbvs: &[],
            root_srvs: &[(SLOT_STRIDES, 0)],
            root_srvs_biased: &[false],
            root_uavs: &[],
        }];
        assert!(MultiPlan::build_with(&empty, true).is_none());

        let too_big = [StageLayout {
            uses_memory: false,
            user_data: Some((0, 64)),
            root_cbvs: &[(0, 1)],
            root_srvs: &[],
            root_srvs_biased: &[],
            root_uavs: &[],
        }];
        assert!(MultiPlan::build_with(&too_big, true).is_none());
    }

    #[test]
    fn multi_plan_heap_root_views_have_empty_tabled_views() {
        use portside_shader::emit::{SLOT_FAULTS, SLOT_STRIDES, SLOT_TABLE_STRIDES};

        // MS + PS pipeline whose title root SRV/UAVs were lowered to SM 6.6
        // `ResourceDescriptorHeap` indices (`USER_ROOT_SRV` / `USER_ROOT_UAV` in
        // `user_data`): only internal host slots remain in `root_srvs`/`root_uavs`.
        let stages = [
            StageLayout {
                uses_memory: false,
                user_data: Some((0, 16)),
                root_cbvs: &[],
                root_srvs: &[(SLOT_STRIDES, 1)],
                root_srvs_biased: &[false],
                root_uavs: &[],
            },
            StageLayout {
                uses_memory: false,
                user_data: Some((2, 16)),
                root_cbvs: &[],
                root_srvs: &[(SLOT_TABLE_STRIDES, 3)],
                root_srvs_biased: &[false],
                root_uavs: &[(SLOT_FAULTS, 4)],
            },
        ];
        let plan = MultiPlan::build_with(&stages, true).expect("heap root-view plan must succeed");
        assert!(
            plan.tabled_views.is_empty(),
            "heap root views must leave tabled_views empty"
        );
        assert_eq!(plan.payload_dwords, 32);
        assert_eq!(plan.stride(10), Some(32 * 4 + 12));

        // Exact UAV write sync masks: read-only mesh+pixel (even with heap SRVs) is 0.
        assert_eq!(stage_uav_write_sync("mesh", false, false, false, false, false), 0);
        assert_eq!(stage_uav_write_sync("pixel", false, false, false, false, false), 0);
        assert_eq!(stage_uav_write_sync("compute", false, false, false, false, false), 0);
        // Image store in pixel stage -> PIXEL_SHADING.
        assert_eq!(
            stage_uav_write_sync("pixel", false, true, false, false, false),
            D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32
        );
        // Buffer store in mesh stage -> VERTEX_SHADING.
        assert_eq!(
            stage_uav_write_sync("mesh", true, false, false, false, false),
            D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32
        );
        // Heap root UAV (`USER_ROOT_UAV`) -> writes_uav == true with stage sync mask.
        assert_eq!(
            stage_uav_write_sync("compute", false, false, false, false, true),
            D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32
        );
        assert_eq!(
            stage_uav_write_sync("mesh", false, false, false, false, true),
            D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32
        );
    }

    #[test]
    fn root_sig_hash_distinguishes_device_and_digest() {
        use std::hash::{BuildHasher, BuildHasherDefault};
        let bh = BuildHasherDefault::<RootSigHash>::default();
        let d1 = *blake3::hash(b"root-sig-a").as_bytes();
        let d2 = *blake3::hash(b"root-sig-b").as_bytes();
        let h_a1 = bh.hash_one((0x1000usize, d1));
        let h_a2 = bh.hash_one((0x1000usize, d2));
        let h_b1 = bh.hash_one((0x2000usize, d1));
        assert_eq!(h_a1, bh.hash_one((0x1000usize, d1)));
        assert_ne!(h_a1, h_a2);
        assert_ne!(h_a1, h_b1);
        // Cached AtomicU8 env fast paths stay idempotent across repeated calls.
        assert_eq!(bounded_root_srvs(), bounded_root_srvs());
        assert_eq!(bvh_quarantine_on(), bvh_quarantine_on());
    }

    #[test]
    fn reorder_safe_mesh_depth_only_and_opaque_states() {
        // Depth-only shadow cascade (LESS_EQUAL, WRITE_ALL, 0 RTs) -> true.
        let mut shadow = GraphicsState::default();
        shadow.targets.NumRenderTargets = 0;
        shadow.depth.DepthEnable = true.into();
        shadow.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        shadow.depth.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        assert!(compute_reorder_safe_mesh(&shadow, false, true, false));

        // Depth-only reverse-Z (GREATER_EQUAL) with read-only stencil (all KEEP ops) -> true.
        shadow.depth.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
        shadow.depth.StencilEnable = true.into();
        shadow.depth.FrontFace.StencilFunc = D3D12_COMPARISON_FUNC_EQUAL;
        shadow.depth.BackFace.StencilFunc = D3D12_COMPARISON_FUNC_EQUAL;
        assert!(compute_reorder_safe_mesh(&shadow, false, true, false));

        // Depth-only with stencil write (REPLACE), WRITE_ZERO, or DepthFunc ALWAYS -> false.
        let mut shadow_stencil_write = GraphicsState::default();
        shadow_stencil_write.targets.NumRenderTargets = 0;
        shadow_stencil_write.depth.StencilEnable = true.into();
        shadow_stencil_write.depth.FrontFace.StencilPassOp = D3D12_STENCIL_OP_REPLACE;
        assert!(!compute_reorder_safe_mesh(&shadow_stencil_write, false, true, false));

        let mut shadow_no_write = GraphicsState::default();
        shadow_no_write.targets.NumRenderTargets = 0;
        shadow_no_write.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        assert!(!compute_reorder_safe_mesh(&shadow_no_write, false, true, false));

        let mut shadow_always = GraphicsState::default();
        shadow_always.targets.NumRenderTargets = 0;
        shadow_always.depth.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        assert!(!compute_reorder_safe_mesh(&shadow_always, false, true, false));

        // Opaque G-buffer (LESS, WRITE_ALL, 4 RTs, no blend, stencil ALWAYS/REPLACE) -> true.
        let mut gbuf = GraphicsState::default();
        gbuf.targets = targets(&[
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ]);
        gbuf.depth.DepthEnable = true.into();
        gbuf.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        gbuf.depth.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        gbuf.depth.StencilEnable = true.into();
        let replace = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_REPLACE,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        gbuf.depth.FrontFace = replace;
        gbuf.depth.BackFace = replace;
        assert!(compute_reorder_safe_mesh(&gbuf, false, true, false));

        // IndependentBlendEnable = false ignores RenderTarget[1..]; inactive RTs (>= 4) ignored too.
        gbuf.blend.IndependentBlendEnable = false.into();
        gbuf.blend.RenderTarget[1].BlendEnable = true.into();
        assert!(compute_reorder_safe_mesh(&gbuf, false, true, false));
        gbuf.blend.RenderTarget[1].BlendEnable = false.into();
        gbuf.blend.IndependentBlendEnable = true.into();
        gbuf.blend.RenderTarget[4].BlendEnable = true.into();
        assert!(compute_reorder_safe_mesh(&gbuf, false, true, false));
        gbuf.blend.RenderTarget[2].BlendEnable = true.into();
        assert!(!compute_reorder_safe_mesh(&gbuf, false, true, false));

        // Z-prepass (EQUAL, WRITE_ZERO, no blend) -> true.
        let mut zpre = GraphicsState::default();
        zpre.targets = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT]);
        zpre.depth.DepthEnable = true.into();
        zpre.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        zpre.depth.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL;
        assert!(compute_reorder_safe_mesh(&zpre, false, true, false));

        // Non-EQUAL depth-read overlay (WRITE_ZERO + LESS_EQUAL) -> false.
        zpre.depth.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
        assert!(!compute_reorder_safe_mesh(&zpre, false, true, false));
    }

    #[test]
    fn reorder_safe_mesh_rejects_unsafe_states() {
        let base_opaque = || {
            let mut g = GraphicsState::default();
            g.targets = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM]);
            g
        };

        // Sanity baseline.
        assert!(compute_reorder_safe_mesh(&base_opaque(), false, true, false));

        // Alpha-blended transparent (BlendEnable = true) -> false.
        let mut blended = base_opaque();
        blended.blend.RenderTarget[0].BlendEnable = true.into();
        assert!(!compute_reorder_safe_mesh(&blended, false, true, false));

        // LogicOpEnable = true -> false.
        let mut logic_op = base_opaque();
        logic_op.blend.RenderTarget[0].LogicOpEnable = true.into();
        assert!(!compute_reorder_safe_mesh(&logic_op, false, true, false));

        // AlphaToCoverageEnable = true -> false (both RTV and depth-only).
        let mut a2c = base_opaque();
        a2c.blend.AlphaToCoverageEnable = true.into();
        assert!(!compute_reorder_safe_mesh(&a2c, false, true, false));
        a2c.targets.NumRenderTargets = 0;
        assert!(!compute_reorder_safe_mesh(&a2c, false, true, false));

        // writes_uav = true, has_multi_plan = false, ps_writes_depth = true -> false.
        let ok = base_opaque();
        assert!(!compute_reorder_safe_mesh(&ok, true, true, false));
        assert!(!compute_reorder_safe_mesh(&ok, false, false, false));
        assert!(!compute_reorder_safe_mesh(&ok, false, true, true));

        // Conservative rasterization ON -> false.
        let mut conserv = base_opaque();
        conserv.rasterizer.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON;
        assert!(!compute_reorder_safe_mesh(&conserv, false, true, false));

        // DepthEnable = false (UI/post) -> false.
        let mut no_depth = base_opaque();
        no_depth.depth.DepthEnable = false.into();
        assert!(!compute_reorder_safe_mesh(&no_depth, false, true, false));

        // Depth bounds test enabled on depth-writing pipeline -> false.
        let mut bounds = base_opaque();
        bounds.depth_bounds = true;
        assert!(!compute_reorder_safe_mesh(&bounds, false, true, false));

        // Stencil INCR_SAT (front or back) -> false.
        let mut incr_front = base_opaque();
        incr_front.depth.StencilEnable = true.into();
        incr_front.depth.FrontFace.StencilPassOp = D3D12_STENCIL_OP_INCR_SAT;
        assert!(!compute_reorder_safe_mesh(&incr_front, false, true, false));

        let mut incr_back = base_opaque();
        incr_back.depth.StencilEnable = true.into();
        incr_back.depth.BackFace.StencilPassOp = D3D12_STENCIL_OP_INCR_SAT;
        assert!(!compute_reorder_safe_mesh(&incr_back, false, true, false));

        // StencilFunc == EQUAL with WRITE (REPLACE) or read-only KEEP on opaque RTV -> false (conservative).
        let mut eq_write = base_opaque();
        eq_write.depth.StencilEnable = true.into();
        eq_write.depth.FrontFace.StencilFunc = D3D12_COMPARISON_FUNC_EQUAL;
        eq_write.depth.FrontFace.StencilPassOp = D3D12_STENCIL_OP_REPLACE;
        eq_write.depth.BackFace = eq_write.depth.FrontFace;
        assert!(!compute_reorder_safe_mesh(&eq_write, false, true, false));

        let mut eq_keep = base_opaque();
        eq_keep.depth.StencilEnable = true.into();
        eq_keep.depth.FrontFace.StencilFunc = D3D12_COMPARISON_FUNC_EQUAL;
        eq_keep.depth.BackFace.StencilFunc = D3D12_COMPARISON_FUNC_EQUAL;
        assert!(!compute_reorder_safe_mesh(&eq_keep, false, true, false));

        // StencilDepthFailOp != KEEP even when StencilFunc == ALWAYS -> false.
        let mut dfail = base_opaque();
        dfail.depth.StencilEnable = true.into();
        dfail.depth.FrontFace.StencilDepthFailOp = D3D12_STENCIL_OP_REPLACE;
        assert!(!compute_reorder_safe_mesh(&dfail, false, true, false));
    }

    #[test]
    fn dxil_ps_writes_depth_inspects_osg1_psv0_and_sfi0() {
        let build_dxbc = |parts: &[(&[u8; 4], &[u8])]| -> Vec<u8> {
            let table = 0x20 + 4 * parts.len();
            let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
            let mut out = Vec::with_capacity(total);
            out.extend_from_slice(b"DXBC");
            out.extend_from_slice(&[0u8; 16]);
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&(total as u32).to_le_bytes());
            out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
            let mut off = table;
            for (_, d) in parts {
                out.extend_from_slice(&(off as u32).to_le_bytes());
                off += 8 + d.len();
            }
            for (fourcc, d) in parts {
                out.extend_from_slice(*fourcc);
                out.extend_from_slice(&(d.len() as u32).to_le_bytes());
                out.extend_from_slice(d);
            }
            out
        };
        let build_osg1 = |sys_vals: &[u32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(8 + 32 * sys_vals.len());
            out.extend_from_slice(&(sys_vals.len() as u32).to_le_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            for &sv in sys_vals {
                let mut row = [0u8; 32];
                row[12..16].copy_from_slice(&sv.to_le_bytes());
                out.extend_from_slice(&row);
            }
            out
        };

        // Empty OSG1 (e.g. discard-only alpha-test shadow PS) -> false.
        let empty_osg1 = build_osg1(&[]);
        assert!(!dxil_ps_writes_depth(&build_dxbc(&[(b"OSG1", &empty_osg1)])));

        // SV_Target0 (64) only -> false.
        let rt0_osg1 = build_osg1(&[64]);
        assert!(!dxil_ps_writes_depth(&build_dxbc(&[(b"OSG1", &rt0_osg1)])));

        // SV_Depth (65), SV_DepthGreaterEqual (67), SV_DepthLessEqual (68), SV_StencilRef (69) -> true.
        for sv in [65u32, 67, 68, 69] {
            let osg1 = build_osg1(&[64, sv]);
            assert!(
                dxil_ps_writes_depth(&build_dxbc(&[(b"OSG1", &osg1)])),
                "system value {sv} must mark PS as writing depth/stencil"
            );
        }

        // PSV0 DepthOutput = 1 on pixel stage (stage = 0) -> true; vertex stage (stage = 1) -> false.
        let mut psv_ps = vec![0u8; 52];
        psv_ps[0..4].copy_from_slice(&48u32.to_le_bytes());
        psv_ps[4] = 1; // PSInfo.DepthOutput = true
        psv_ps[4 + 24] = 0; // Pixel
        assert!(dxil_ps_writes_depth(&build_dxbc(&[
            (b"OSG1", &rt0_osg1),
            (b"PSV0", &psv_ps),
        ])));
        psv_ps[4 + 24] = 1; // Vertex (flag means SV_Position, not PS depth)
        assert!(!dxil_ps_writes_depth(&build_dxbc(&[
            (b"OSG1", &rt0_osg1),
            (b"PSV0", &psv_ps),
        ])));

        // SFI0 SHADER_FEATURE_STENCIL_REF (0x200) -> true.
        let sfi0 = 0x200u64.to_le_bytes();
        assert!(dxil_ps_writes_depth(&build_dxbc(&[
            (b"OSG1", &rt0_osg1),
            (b"SFI0", &sfi0),
        ])));

        // Non-DXBC, missing OSG1, or truncated OSG1 -> conservatively true.
        assert!(dxil_ps_writes_depth(b"not dxbc"));
        assert!(dxil_ps_writes_depth(&build_dxbc(&[(b"SFI0", &[0; 8])])));
        assert!(dxil_ps_writes_depth(&build_dxbc(&[(b"OSG1", &[1, 0, 0, 0, 8, 0, 0, 0])])));
    }

    #[test]
    fn graphics_state_text_formats_depth_stencil_cull_and_blend() {
        let g = GraphicsState::default();
        let plain = g.state_text(false);
        assert!(plain.contains("depth true write 1 func 2;"));
        assert!(!plain.contains("bounds true"));
        assert!(plain.contains("stencil false"));
        assert!(plain.contains("cull 3 front-ccw false;"));
        assert!(plain.contains("blend false"));
        let bounded = g.state_text(true);
        assert!(bounded.contains("depth true write 1 func 2 bounds true;"));
    }
}
