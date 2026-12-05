//! A stand-in for the indirect light the title traces rays for.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held. Right after that program the light is raised to an estimate
//! and bounded by a multiple of it.
//!
//! That a stand-in can be put there, and in which of the program's images,
//! is beloooo's find (Portside-Belobug-AMD, 06031237, 4f45ab88, cd9f78ce,
//! GPL-3.0-or-later), which puts a constant there, shaded in creases from the
//! scene's depth. The estimate here is worked out from the frame instead, so
//! it follows the hour, the room and its lamps by itself: the light the
//! visible surfaces send out (the title keeps it for its own screen traces:
//! `CS_CacheScreenSpaceRadiance`, the frame before) is averaged in 64x36
//! cells, and every point gets the mean of the cells weighted by the share of
//! its surroundings they cover, as a directional value (first-order harmonics
//! at 160x90 points, taken between them by depth).
//!
//! What it assumes: what is not on screen sends out what is (with a slow
//! mean of the last seconds, so that turning into a dark corner is not black
//! at once). No occlusion but the creases'.
//!
//! `PORTSIDE_AMBIENT`:
//! - unset or `0`/`off`: the title's own output.
//! - a number: that share of the estimate (1: all of it).
//! - `constant:<level>`: the constant, as beloooo's fork has it.
//!
//! `PORTSIDE_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//! `PORTSIDE_AMBIENT_ONCE=1`: one bounce of the title's own light, without the
//! stand-in's light coming back to it ([`once`]).
//!
//! The air of a room is lit by the same probes: without rays they hold the
//! sky's light indoors too, a brown veil at sunset. `PORTSIDE_AMBIENT_AIR`
//! bounds what the air scatters by a multiple of the light around.
//!
//! Reflections are traced too, at half the picture's size: rays the
//! title's screen-space march resolves (`CS_ResolveScreenSpace`) take the
//! light seen on screen; the others go to the structures, find nothing, and
//! `CS_RayMiss` gives each the sky's light from the sky's cube maps (in a
//! cutscene frame, capture haze2: 10 to 30 against 0.01 to 0.1 for the room
//! the eyes and floors are in, and blue). `PORTSIDE_AMBIENT_SPECULAR` puts in,
//! right after that program, the same estimate taken along the reflected
//! direction ([`Role::Miss`]); the screen-space resolve that comes next
//! still writes what it found over it.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering as AtomicOrdering};

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters (the last program
    /// that writes that volume before it is summed up along the view).
    Air,
    /// Gives the reflection rays that found nothing the sky's light
    /// (`CS_RayMiss`, not `CS_RayMiss_Volumetrics` nor the screen probes').
    Miss,
}

/// The program's part in this, by its name in the container.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else if is_miss(container) {
        Some(Role::Miss)
    } else {
        None
    }
}

/// `CS_RayMiss_` and the eight hex digits of a variant's hash.
fn is_miss(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_RayMiss_";
    container.windows(NAME.len() + 9).any(|w| {
        w.starts_with(NAME) && w[NAME.len()..NAME.len() + 8].iter().all(u8::is_ascii_hexdigit) && w[NAME.len() + 8] == b'_'
    })
}

/// Where the resolve writes the diffuse light (R9G9B9E5 as 32-bit integers)
/// and reads the scene's depth, and where the other writes the light of
/// visible surfaces: root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
/// Where the light the air scatters is.
pub(crate) const AIR: (u8, u32) = (1, 32);
/// Where the miss program writes the reflected light (R11G11B10, half the
/// picture's size) and where it reads the depth it is given (a 32-bit depth
/// of the picture's size).
pub(crate) const MISS_LIGHT: (u8, u32) = (1, 104);
pub(crate) const MISS_DEPTH: (u8, u32) = (0, 1000);
/// The miss program's first root constant: which surfaces its rays are of.
pub(crate) const MISS_OPAQUE: u32 = 0;
pub(crate) const MISS_ALPHA: u32 = 1;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    Estimate(f32),
    Constant(f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| parse(&std::env::var("PORTSIDE_AMBIENT").unwrap_or_default()))
}

/// Whether a stand-in is on (for the diffuse light or for reflections):
/// set, and the title's rays find nothing.
pub(crate) fn on() -> bool {
    (set() != Set::Off || specular().is_some()) && !crate::pipeline::builder_runs()
}

/// [`on`] for one program's part. With the structure builder running, `PORTSIDE_AMBIENT_RT_MISS=1`
/// (set by the launcher with ray tracing on) keeps the reflections' stand-in for rays that found
/// nothing ([`Role::Miss`], with the [`Role::Radiance`] it reads): indoors those rays otherwise
/// take the sky's light (eyes glowed white with ray tracing on, 1 Dec), while the traced diffuse
/// light and shadows stay the title's. Without the builder: [`on`].
pub(crate) fn on_for(role: Role) -> bool {
    if on() {
        return true;
    }
    static RT_MISS: OnceLock<bool> = OnceLock::new();
    matches!(role, Role::Miss | Role::Radiance)
        && specular().is_some()
        && crate::pipeline::builder_runs()
        && *RT_MISS.get_or_init(|| std::env::var_os("PORTSIDE_AMBIENT_RT_MISS").is_some_and(|v| v == "1"))
}

/// `PORTSIDE_AMBIENT_SPECULAR=<share>[,<sky>]`: reflections whose rays found
/// nothing take `share` of the estimate along the reflected direction
/// instead of the sky's light; `sky` (0 to 1, 0 if not given) of them stays
/// the title's sky, made no brighter than the estimate. Unset or 0: the
/// title's sky.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Specular {
    share: f32,
    sky: f32,
}

fn parse_specular(set: &str) -> Option<Specular> {
    let mut parts = set.split(',').map(|t| t.trim().parse::<f32>().ok().filter(|v| v.is_finite()));
    let share = parts.next().flatten().filter(|v| *v > 0.0)?;
    let sky = parts.next().flatten().map_or(0.0, |v| v.clamp(0.0, 1.0));
    Some(Specular { share, sky })
}

fn specular() -> Option<Specular> {
    static SET: OnceLock<Option<Specular>> = OnceLock::new();
    *SET.get_or_init(|| parse_specular(&std::env::var("PORTSIDE_AMBIENT_SPECULAR").unwrap_or_default()))
}

/// `PORTSIDE_AMBIENT_ONCE=1`: the estimate is one bounce of the light the
/// title's own lighting put there, not of the stand-in's too.
///
/// The light the visible surfaces send out (the estimate's source) is that of
/// the frame before, which the stand-in had raised: its own light comes back
/// to it, reflected. With a share `level` of what surfaces send out, and
/// surfaces sending out a share `a` of the light they get (`e` their own),
/// the light settles at `level * e / (1 - level * a)` instead of
/// `level * (a * l + e)`: at 0.8 and walls that send out 0.6, 1.9 times
/// one bounce, more near pale surfaces and lamps (the overexposed rooms).
/// With this switch the raise notes, at the 25 places of each cell that the
/// next keep reads, which share of the light there is the title's own; the
/// keep counts each place's light by that share. Light that is the
/// surface's own (lamps) is counted down as well where the stand-in raised
/// it: shortcut, no albedo to tell the two apart.
fn once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_AMBIENT_ONCE").is_some_and(|v| v == "1"))
}

/// The most the air scatters, as a multiple of the light around
/// (`PORTSIDE_AMBIENT_AIR=<multiple>`; unset or 0: what the title has).
fn air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("PORTSIDE_AMBIENT_AIR").unwrap_or_default();
        set.trim().parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0).unwrap_or(0.0)
    })
}

/// Strength and radius of the creases' shade.
fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6];
        let set = std::env::var("PORTSIDE_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

/// Whether race-free GPU-side deduplication of `place` + `gather` across
/// `Miss` and `Resolve` passes in the same frame is enabled
/// (`PORTSIDE_AMBIENT_DEDUP`; on by default, `0` opts out).
fn dedup() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PORTSIDE_AMBIENT_DEDUP").is_none_or(|v| v != "0"))
}

/// Maps a monotonic present sequence number into a non-zero 32-bit GPU stamp
/// (`0` is reserved for cleared/disabled stamps).
fn non_zero_stamp(seq: impl Into<u64>) -> u32 {
    (seq.into() % u64::from(u32::MAX - 1)) as u32 + 1
}

/// Folds a 64-bit host depth resource identity into a 32-bit stamp tag.
fn depth_stamp(depth_resource: usize) -> u32 {
    let ptr = depth_resource as u64;
    (ptr as u32) ^ ((ptr >> 32) as u32)
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=14, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; float once;
    uint stamp_frame; uint stamp_depth;
};
Texture2D<float> depth : register(t0);
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are, from SHARES on the share of the title's own
// light at each of the 25 places of a cell the keep reads (x; y: written),
// then STAMP (committed frame/depth/size after gather) and STAMP_NEEDED.
#define SHARES (2 * CELLS + 1)
#define STAMP (SHARES + 25 * CELLS)
#define STAMP_NEEDED (STAMP + 1)
RWStructuredBuffer<float4> cells : register(u1);
// Four float4s (64 bytes, one GPU cache line) per point: red, green and blue
// (each a direction and mean), plus cached depth `p.z` in slot 3 (.x) so
// `raise` and `reflect_light` skip 4 extra strided depth texture fetches per pixel.
#define POINT_STRIDE 4u
#define AIR_Z_STEP 8u
RWStructuredBuffer<float4> points : register(u2);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen_fast(int2 p, int2 max_p, float2 inv_size2, float2 proj) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), max_p), 0));
    float z = min(near * rcp(max(d, 1e-7)), 1000.0);
    float2 ndc = (float2(p) + 0.5) * inv_size2 - 1.0;
    return float3(ndc * proj * z, z);
}
float3 seen(int2 p, float2 size) {
    return seen_fast(p, int2(size) - 1, 2.0 / size, float2(tan_y * size.x / size.y, -tan_y));
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float2 scale = float2(w, h) / float2(CX, CY);
    float2 base_xy = float2(at.xy);
    uint share_base = (at.y * CX + at.x) * 25u;
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) {
        [unroll]
        for (uint x = 0; x < 5; x++) {
            uint2 p = uint2((base_xy + (float2(x, y) + 0.5) * 0.2) * scale);
            float3 c = radiance[p];
            c = all(isfinite(c)) ? max(c, 0.0) : 0.0;
            // Lamps and glints count, but not for everything.
            c *= rcp(max(1.0, dot(c, LUMA) * 0.05));
            // Not the stand-in's own light, reflected (`once`).
            if (once > 0.0) {
                float4 share = cells[SHARES + share_base + y * 5u + x];
                if (share.y > 0.0) c *= saturate(share.x);
            }
            sum += c;
        }
    }
    cells[at.y * CX + at.x] = float4(sum * 0.04, 1.0);
}
groupshared float3 mean_partial[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void mean(uint gi : SV_GroupIndex) {
    float3 sum = 0;
    for (uint i = gi; i < CELLS; i += 64u) sum += cells[i].rgb;
    mean_partial[gi] = sum;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (gi < stride) mean_partial[gi] += mean_partial[gi + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0u) {
        float4 was = cells[CELLS];
        float3 now = mean_partial[0] / CELLS;
        cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, follow) : now, 1.0);
        // Fresh radiance for the frame invalidates any prior place+gather stamp.
        cells[STAMP] = asfloat(uint4(0u, 0u, 0u, 0u));
    }
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    uint4 prev = asuint(cells[STAMP]);
    bool skip = stamp_frame != 0u
        && prev.x == stamp_frame
        && prev.y == stamp_depth
        && prev.z == width
        && prev.w == height;
    if (at.x == 0u && at.y == 0u) {
        cells[STAMP_NEEDED] = asfloat(uint4(skip ? 0u : 1u, 0u, 0u, 0u));
    }
    if (skip) return;
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef GATHER
groupshared uint sc_needed;
groupshared float4 sc_pos[256];
groupshared float4 sc_col[256];
groupshared float4 sc_pt[32];
[RootSignature(RS)]
[numthreads(32, 4, 1)]
void gather(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    if (gi == 0u) sc_needed = asuint(cells[STAMP_NEEDED].x);
    GroupMemoryBarrierWithGroupSync();
    if (sc_needed == 0u) return;

    uint lane = gt.x;
    uint sub = gt.y;
    uint px = gid.x * 32u + lane;
    uint py = gid.y;

    // Warp 0 fetches the 32 world-space points once (1 depth load per point) and
    // shares them with all 4 split-K warps via the tile-0 barrier.
    if (sub == 0u) {
        float2 size = float2(width, height);
        float3 p0 = seen(int2((float2(px, py) + 0.5) * size / float2(PX, PY)), size);
        sc_pt[lane] = float4(p0, 0.25 + 0.0025 * p0.z * p0.z);
    }

    float whole = 0.0;
    float3 toward = 0.0, light = 0.0, red = 0.0, green = 0.0, blue = 0.0;
    uint sub_off = sub * 64u;

    // 9 tiles x 256 cells = 2,304 cells (all 64x36 cells, exact).
    // Each of the 128 threads loads 2 cells in parallel into groupshared memory;
    // each of the 4 split-K warps accumulates its own 64-cell slice (576 cells/thread).
    // NOTE: Never use `[unroll(N)]` with N < trip_count in FXC — FXC silently
    // truncates the loop to N iterations! Use a nested 4-wide `[unroll]` instead.
    for (uint base = 0u; base < CELLS; base += 256u) {
        float4 p0 = cells[CELLS + 1u + base + gi];
        float4 c0 = cells[base + gi];
        float4 p1 = cells[CELLS + 1u + base + 128u + gi];
        float4 c1 = cells[base + 128u + gi];
        sc_pos[gi] = p0;
        sc_col[gi] = c0;
        sc_pos[gi + 128u] = p1;
        sc_col[gi + 128u] = c1;
        GroupMemoryBarrierWithGroupSync();

        float4 pt = sc_pt[lane];
        float3 p = pt.xyz;
        float r2 = pt.w;
        float qr2 = 0.25 * r2;

        for (uint k = 0u; k < 64u; k += 4u) {
            [unroll]
            for (uint j = 0u; j < 4u; j++) {
                uint idx = sub_off + k + j;
                float4 c = sc_pos[idx];
                float3 L = sc_col[idx].rgb;
                float3 d = c.xyz - p;
                float dd = dot(d, d);
                float w = c.w * rcp(dd + r2);
                float3 wdir = d * (w * rsqrt(dd + qr2));
                whole += w;
                toward += wdir;
                light += w * L;
                red += L.r * wdir;
                green += L.g * wdir;
                blue += L.b * wdir;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Reuse sc_pos/sc_col (dead after the final post-compute barrier) to reduce
    // warps 1..3 into warp 0 with zero extra groupshared memory.
    if (sub > 0u) {
        uint s = (sub - 1u) * 64u + lane;
        sc_pos[s] = float4(red, light.r);
        sc_pos[s + 32u] = float4(green, light.g);
        sc_col[s] = float4(blue, light.b);
        sc_col[s + 32u] = float4(toward, whole);
    }
    GroupMemoryBarrierWithGroupSync();

    if (sub == 0u) {
        [unroll]
        for (uint u = 0u; u < 3u; u++) {
            uint s = u * 64u + lane;
            float4 r_lr = sc_pos[s];
            float4 g_lg = sc_pos[s + 32u];
            float4 b_lb = sc_col[s];
            float4 tw_w = sc_col[s + 32u];
            red += r_lr.xyz;
            green += g_lg.xyz;
            blue += b_lb.xyz;
            light += float3(r_lr.w, g_lg.w, b_lb.w);
            toward += tw_w.xyz;
            whole += tw_w.w;
        }
        float inv_whole = rcp(max(whole, 1e-6));
        light *= inv_whole;
        toward *= inv_whole;
        uint at0 = (py * PX + px) * POINT_STRIDE;
        points[at0] = float4(red * inv_whole - light.r * toward, light.r);
        points[at0 + 1u] = float4(green * inv_whole - light.g * toward, light.g);
        points[at0 + 2u] = float4(blue * inv_whole - light.b * toward, light.b);
        points[at0 + 3u] = float4(sc_pt[lane].z, 0.0, 0.0, 0.0);
    }
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
// No more than a multiple of the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is).
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    uint z0 = at.z * AIR_Z_STEP;
    if (at.x >= w || at.y >= h || z0 >= d) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * POINT_STRIDE;
    float3 seen_there = float3(points[at0].w, points[at0 + 1u].w, points[at0 + 2u].w);
    float room_luma = dot(cells[CELLS].rgb, LUMA);
    float seen_luma = dot(seen_there, LUMA);
    float inv_d = rcp(float(d));
    float cap0 = air * room_luma;
    float cap_step = air * (seen_luma - room_luma) * inv_d;
    uint z1 = min(z0 + AIR_Z_STEP, d);
    for (uint z = z0; z < z1; z++) {
        uint3 coord = uint3(at.xy, z);
        float cap = cap0 + float(z) * cap_step;
        float3 c = scattered[coord];
        float has = dot(c, LUMA);
        if (has > cap) scattered[coord] = c * (cap / has);
    }
}
#endif

#ifdef REFLECT
RWTexture2D<float3> reflected : register(u0);
groupshared float3 sh_ref_room;
groupshared float4 sh_ref_pts[64];
groupshared float sh_ref_h[72];
groupshared float sh_ref_v[72];
// Each texel of the reflections' image (half the picture's size): the light
// the points around send along the reflected direction, as `raise` takes it
// along the normal; `level` is the share, `constant` the share of the
// title's sky kept, made no brighter than that.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void reflect_light(uint3 at : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    // Nested `if` prevents FXC from hoisting the global UAV load onto all pixels.
    if (at.x == 0u && at.y == 0u && stamp_frame != 0u) {
        if (asuint(cells[STAMP_NEEDED].x) != 0u) {
            cells[STAMP] = asfloat(uint4(stamp_frame, stamp_depth, width, height));
        }
    }
    uint w, h;
    reflected.GetDimensions(w, h);
    bool in_bounds = at.x < w && at.y < h;
    float2 size = float2(width, height);
    float2 inv_size = 1.0 / size;
    int2 max_p = int2(width, height) - 1;
    bool half_res = (width == w * 2u) && (height == h * 2u);
    int2 p, base_p, end_p;
    if (half_res) {
        p = int2(at.xy) * 2 + 1;
        base_p = int2(gid.xy * 8u) * 2 + 1;
        end_p = base_p + 14;
    } else {
        float2 inv_wh = size / float2(w, h);
        p = int2((float2(at.xy) + 0.5) * inv_wh);
        base_p = int2((float2(gid.xy * 8u) + 0.5) * inv_wh);
        end_p = int2((float2(gid.xy * 8u + 7u) + 0.5) * inv_wh);
    }

    // All 64 threads participate before the single barrier (safe for non-multiple-of-8 sizes).
    float zc = min(near * rcp(max(depth.Load(int3(clamp(p, int2(0, 0), max_p), 0)), 1e-7)), 1000.0);

    float2 grid_scale = float2(PX, PY) * inv_size;
    int2 q0 = clamp(int2(floor((float2(base_p) + 0.5) * grid_scale - 0.5001)), int2(0, 0), int2(PX - 1, PY - 1));
    int2 q1 = clamp(int2(floor((float2(end_p) + 0.5) * grid_scale - 0.4999)) + 1, int2(0, 0), int2(PX - 1, PY - 1));
    bool use_sh_pts = (q1.x - q0.x < 4) && (q1.y - q0.y < 4);
    if (use_sh_pts) {
        uint pt_idx = gi >> 2u;
        uint pt_comp = gi & 3u;
        int2 qp = min(q0 + int2(pt_idx & 3u, pt_idx >> 2u), int2(PX - 1, PY - 1));
        sh_ref_pts[gi] = points[(uint(qp.y) * PX + uint(qp.x)) * POINT_STRIDE + pt_comp];
    }
    if (gi == 0u) {
        sh_ref_room = cells[CELLS].rgb;
    }

    // In the standard half-res (2x) case, adjacent threads share horizontal (even,odd)
    // and vertical (odd,even) neighbor depth samples: 3.25 loads/thread vs 5.0.
    float zl = 0.0, zu = 0.0;
    if (half_res) {
        float dl = depth.Load(int3(clamp(p + int2(-1, 0), int2(0, 0), max_p), 0));
        zl = min(near * rcp(max(dl, 1e-7)), 1000.0);
        sh_ref_h[gt.y * 9u + gt.x] = zl;

        float du = depth.Load(int3(clamp(p + int2(0, -1), int2(0, 0), max_p), 0));
        zu = min(near * rcp(max(du, 1e-7)), 1000.0);
        sh_ref_v[gt.y * 8u + gt.x] = zu;

        if (gi < 16u) {
            bool is_right = gi < 8u;
            uint idx = gi & 7u;
            int2 eq = is_right
                ? (base_p + int2(15, int(idx) * 2))
                : (base_p + int2(int(idx) * 2, 15));
            float de = depth.Load(int3(clamp(eq, int2(0, 0), max_p), 0));
            float ze = min(near * rcp(max(de, 1e-7)), 1000.0);
            if (is_right) {
                sh_ref_h[idx * 9u + 8u] = ze;
            } else {
                sh_ref_v[64u + idx] = ze;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Nothing is reflected by the sky or out-of-bounds threads.
    if (!in_bounds || zc >= 999.0) return;

    float zr, zd;
    if (half_res) {
        zr = sh_ref_h[gt.y * 9u + gt.x + 1u];
        zd = sh_ref_v[(gt.y + 1u) * 8u + gt.x];
    } else {
        zl = min(near * rcp(max(depth.Load(int3(clamp(p + int2(-1, 0), int2(0, 0), max_p), 0)), 1e-7)), 1000.0);
        zr = min(near * rcp(max(depth.Load(int3(clamp(p + int2( 1, 0), int2(0, 0), max_p), 0)), 1e-7)), 1000.0);
        zu = min(near * rcp(max(depth.Load(int3(clamp(p + int2( 0,-1), int2(0, 0), max_p), 0)), 1e-7)), 1000.0);
        zd = min(near * rcp(max(depth.Load(int3(clamp(p + int2( 0, 1), int2(0, 0), max_p), 0)), 1e-7)), 1000.0);
    }

    float step_x = (2.0 * tan_y) * inv_size.y;
    float2 proj = float2(tan_y * size.x * inv_size.y, -tan_y);
    float2 ray_c = (float2(p) + 0.5) * float2(step_x, -step_x) - proj;

    // Exact analytical normal from the 5-tap cross stencil (mathematically identical
    // to cross(dy, dx) without catastrophic cancellation at large z).
    bool use_l = abs(zl - zc) < abs(zr - zc);
    float sx = step_x * (use_l ? zl : zr);
    float dzx = use_l ? (zc - zl) : (zr - zc);
    bool use_u = abs(zu - zc) < abs(zd - zc);
    float sy = -step_x * (use_u ? zu : zd);
    float dzy = use_u ? (zc - zu) : (zd - zc);
    float nx = sy * dzx;
    float ny = sx * dzy;
    float nz = -ray_c.x * nx - ray_c.y * ny - sx * sy;
    float3 n = normalize(float3(nx, ny, nz - 1e-9));
    float3 view_dir = float3(ray_c, 1.0);
    if (dot(n, view_dir) > 0.0) n = -n;
    float3 v = normalize(view_dir);
    float3 ray = v - 2.0 * dot(v, n) * n;

    float2 g = (float2(p) + 0.5) * grid_scale - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    float inv_cz = rcp(max(zc, 1e-6));
    int2 q_lo = clamp(g0, int2(0, 0), int2(PX - 1, PY - 1));
    int2 q_hi = clamp(g0 + 1, int2(0, 0), int2(PX - 1, PY - 1));
    if (use_sh_pts) {
        int2 l_lo = q_lo - q0;
        int2 l_hi = q_hi - q0;
        [unroll]
        for (int k = 0; k < 4; k++) {
            int2 lq = int2((k & 1) ? l_hi.x : l_lo.x, (k >> 1) ? l_hi.y : l_lo.y);
            uint loc = (uint(lq.y) * 4u + uint(lq.x)) * 4u;
            float z = sh_ref_pts[loc + 3u].x;
            float2 b = float2((k & 1) ? f.x : 1.0 - f.x, (k >> 1) ? f.y : 1.0 - f.y);
            float wgt = (b.x * b.y + 1e-3) * rcp(0.02 + abs(z - zc) * inv_cz);
            sr += wgt * sh_ref_pts[loc];
            sg += wgt * sh_ref_pts[loc + 1u];
            sb += wgt * sh_ref_pts[loc + 2u];
            sum += wgt;
        }
    } else {
        [unroll]
        for (int k = 0; k < 4; k++) {
            int2 q = int2((k & 1) ? q_hi.x : q_lo.x, (k >> 1) ? q_hi.y : q_lo.y);
            uint at0 = (uint(q.y) * PX + uint(q.x)) * POINT_STRIDE;
            float z = points[at0 + 3u].x;
            float2 b = float2((k & 1) ? f.x : 1.0 - f.x, (k >> 1) ? f.y : 1.0 - f.y);
            float wgt = (b.x * b.y + 1e-3) * rcp(0.02 + abs(z - zc) * inv_cz);
            sr += wgt * points[at0];
            sg += wgt * points[at0 + 1u];
            sb += wgt * points[at0 + 2u];
            sum += wgt;
        }
    }
    float inv_sum = rcp(sum);
    float3 avg = float3(sr.w, sg.w, sb.w) * inv_sum;
    // Radiance from the first moments: three times the direction's share
    // for an even spread of directions, a little less for a smooth image.
    float3 found = avg + (2.0 * inv_sum) * float3(dot(sr.xyz, ray), dot(sg.xyz, ray), dot(sb.xyz, ray));
    found = clamp(found, 0.1 * avg, 3.0 * avg);
    found = lerp(found, sh_ref_room, 0.2) * level;
    found = all(isfinite(found)) ? max(found, 0.0) : 0.0;
    if (constant > 0.0) {
        float3 was = reflected[at.xy];
        was = all(isfinite(was)) ? max(was, 0.0) : 0.0;
        float has = dot(was, LUMA);
        was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
        found = lerp(found, was, constant);
    }
    reflected[at.xy] = found;
}
#endif

#ifdef RAISE
RWTexture2D<uint> light : register(u0);
// 6-tap golden-angle Vogel disk (sqrt((i + 0.5) / 6) * (cos(i * g), sin(i * g))).
static const float2 SSAO_TAPS[6] = {
    float2( 0.28867513,  0.00000000),
    float2(-0.36868444,  0.33774515),
    float2( 0.05643306, -0.64302564),
    float2( 0.46470286,  0.60612259),
    float2(-0.85278689, -0.15084599),
    float2( 0.80783419, -0.51387799),
};
float3 unpack(uint v) {
    // Bit-exact IEEE-754 exp2(float(e) - 24.0) for e in [0, 31] (zero SFU ops).
    float scale = asfloat(((v >> 27u) + 103u) << 23u);
    return float3(v & 511u, (v >> 9u) & 511u, (v >> 18u) & 511u) * scale;
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    // Bit-exact floor(log2(max(top, 1e-9))) + 16 and exp2(24 - e) (zero SFU ops).
    int e = clamp(int(asuint(max(top, 1e-9)) >> 23u) - 111, 0, 31);
    float scale = asfloat(uint(151 - e) << 23u);
    int bump = (top * scale >= 511.5) ? 1 : 0;
    e = min(e + bump, 31);
    scale = asfloat(uint(151 - e) << 23u);
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9u) | (m.b << 18u) | (uint(e) << 27u);
}
groupshared float sh_z[100];
groupshared float4 sh_pts[64];
groupshared float3 sh_room;
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID, uint gi : SV_GroupIndex) {
    // Nested `if` prevents FXC from hoisting the global UAV load onto all pixels.
    if (at.x == 0u && at.y == 0u && constant == 0.0 && stamp_frame != 0u) {
        if (asuint(cells[STAMP_NEEDED].x) != 0u) {
            cells[STAMP] = asfloat(uint4(stamp_frame, stamp_depth, width, height));
        }
    }
    float2 size = float2(width, height);
    float2 inv_size = 1.0 / size;
    int2 max_p = int2(width, height) - 1;
    int2 p = int2(at.xy);

    // Cooperatively populate the 10x10 linear-Z tile (8x8 interior + 32-texel cross
    // halo loaded by warp 0 only with zero divergence; corners are never read),
    // the 4x4 local points cache (1 float4 load/thread instead of 16), and room color.
    // All 64 threads participate before the single barrier (safe for non-multiple-of-8 sizes).
    float zc = min(near * rcp(max(depth.Load(int3(clamp(p, int2(0, 0), max_p), 0)), 1e-7)), 1000.0);
    uint cidx = (gt.y + 1u) * 10u + (gt.x + 1u);
    sh_z[cidx] = zc;

    int2 tile_base = int2(gid.xy * 8u) - 1;
    if (gi < 32u) {
        uint side = gi >> 3u;
        uint off = (gi & 7u) + 1u;
        uint lx = (side < 2u) ? off : ((side == 2u) ? 0u : 9u);
        uint ly = (side < 2u) ? ((side == 0u) ? 0u : 9u) : off;
        int2 hq = clamp(tile_base + int2(lx, ly), int2(0, 0), max_p);
        float dh = depth.Load(int3(hq, 0));
        sh_z[ly * 10u + lx] = min(near * rcp(max(dh, 1e-7)), 1000.0);
    }

    float2 grid_scale = float2(PX, PY) * inv_size;
    int2 base_p = int2(gid.xy * 8u);
    int2 q0 = clamp(int2(floor((float2(base_p) + 0.5) * grid_scale - 0.7501)), int2(0, 0), int2(PX - 1, PY - 1));
    int2 q1 = clamp(int2(floor((float2(base_p + 7) + 0.5) * grid_scale - 0.2499)) + 1, int2(0, 0), int2(PX - 1, PY - 1));
    bool use_sh_pts = (constant == 0.0) && (q1.x - q0.x < 4) && (q1.y - q0.y < 4);
    if (use_sh_pts) {
        uint pt_idx = gi >> 2u;
        uint pt_comp = gi & 3u;
        int2 qp = min(q0 + int2(pt_idx & 3u, pt_idx >> 2u), int2(PX - 1, PY - 1));
        sh_pts[gi] = points[(uint(qp.y) * PX + uint(qp.x)) * POINT_STRIDE + pt_comp];
    }
    if (gi == 0u && constant == 0.0) {
        sh_room = cells[CELLS].rgb;
    }

    GroupMemoryBarrierWithGroupSync();
    if (at.x >= width || at.y >= height) return;

    float step_x = (2.0 * tan_y) * inv_size.y;
    float2 step_xy = float2(step_x, -step_x);
    float2 proj = float2(tan_y * size.x * inv_size.y, -tan_y);
    float2 ray_c = (float2(p) + 0.5) * step_xy - proj;
    float3 c = float3(ray_c * zc, zc);

    // Exact analytical normal from the 5-tap cross stencil in sh_z (mathematically
    // identical to cross(dy, dx) without catastrophic cancellation at large z).
    float zl = sh_z[cidx - 1u];
    float zr = sh_z[cidx + 1u];
    float zu = sh_z[cidx - 10u];
    float zd = sh_z[cidx + 10u];
    bool use_l = abs(zl - zc) < abs(zr - zc);
    float sx = step_x * (use_l ? zl : zr);
    float dzx = use_l ? (zc - zl) : (zr - zc);
    bool use_u = abs(zu - zc) < abs(zd - zc);
    float sy = -step_x * (use_u ? zu : zd);
    float dzy = use_u ? (zc - zu) : (zd - zc);
    float nx = sy * dzx;
    float ny = sx * dzy;
    float nz = -ray_c.x * nx - ray_c.y * ny - sx * sy;
    float3 n = normalize(float3(nx, ny, nz - 1e-9));
    if (dot(n, c) > 0.0) n = -n;

    // How open it is (as in beloooo's cd9f78ce).
    float open = 1.0;
    float inv_cz = rcp(max(zc, 1e-6));
    float px = min((radius / step_x) * inv_cz, 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && zc < 400.0) {
        float sum = 0.0;
        const int N = 6;
        float rs, rc;
        sincos(noise * 6.2831853, rs, rc);
        float rs_px = rs * px;
        float rc_px = rc * px;
        float inv_r2 = rcp(radius * radius);
        float bias = 0.004 * zc + 0.005;
        [unroll]
        for (int i = 0; i < N; i++) {
            float2 t = SSAO_TAPS[i];
            int2 dp = int2(round(float2(t.x * rc_px - t.y * rs_px, t.x * rs_px + t.y * rc_px)));
            int2 sp = clamp(p + dp, int2(0, 0), max_p);
            float zq = min(near * rcp(max(depth.Load(int3(sp, 0)), 1e-7)), 1000.0);
            float2 ray_q = ray_c + float2(dp) * step_xy;
            float3 v = float3(ray_q * zq - c.xy, zq - zc);
            float vv = dot(v, v);
            float over = dot(v, n) - bias;
            sum += max(over, 0.0) * rsqrt(vv + 1e-6) * saturate(1.0 - vv * inv_r2);
        }
        open = saturate(1.0 - strength * (2.0 / N) * sum);
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        light[p] = pack(found);
        return;
    }
    // Between the four points around, those at its own depth first; which
    // four is dithered a little.
    float2 g = (float2(p) + 0.5) * grid_scale - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    int2 q_lo = clamp(g0, int2(0, 0), int2(PX - 1, PY - 1));
    int2 q_hi = clamp(g0 + 1, int2(0, 0), int2(PX - 1, PY - 1));
    if (use_sh_pts) {
        int2 l_lo = q_lo - q0;
        int2 l_hi = q_hi - q0;
        [unroll]
        for (int k = 0; k < 4; k++) {
            int2 lq = int2((k & 1) ? l_hi.x : l_lo.x, (k >> 1) ? l_hi.y : l_lo.y);
            uint loc = (uint(lq.y) * 4u + uint(lq.x)) * 4u;
            float z = sh_pts[loc + 3u].x;
            float2 b = float2((k & 1) ? f.x : 1.0 - f.x, (k >> 1) ? f.y : 1.0 - f.y);
            float w = (b.x * b.y + 1e-3) * rcp(0.02 + abs(z - zc) * inv_cz);
            sr += w * sh_pts[loc];
            sg += w * sh_pts[loc + 1u];
            sb += w * sh_pts[loc + 2u];
            sum += w;
        }
    } else {
        [unroll]
        for (int k = 0; k < 4; k++) {
            int2 q = int2((k & 1) ? q_hi.x : q_lo.x, (k >> 1) ? q_hi.y : q_lo.y);
            uint at0 = (uint(q.y) * PX + uint(q.x)) * POINT_STRIDE;
            float z = points[at0 + 3u].x;
            float2 b = float2((k & 1) ? f.x : 1.0 - f.x, (k >> 1) ? f.y : 1.0 - f.y);
            float w = (b.x * b.y + 1e-3) * rcp(0.02 + abs(z - zc) * inv_cz);
            sr += w * points[at0];
            sg += w * points[at0 + 1u];
            sb += w * points[at0 + 2u];
            sum += w;
        }
    }
    float inv_sum = rcp(sum);
    float3 avg = float3(sr.w, sg.w, sb.w) * inv_sum;
    found = avg + (1.2 * inv_sum) * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n));
    found = clamp(found, 0.2 * avg, 2.5 * avg);
    found = lerp(found, sh_room, 0.2) * level * open;
    float3 was = unpack(light[p]);
    // Magenta/violet garbage the probes' memory held (green far under red and
    // blue): dropped, as Portside-Belobug-AMD does (ambient.rs, "Filter magenta
    // garbage probes"). Seen on an RTX 5080 as a purple-blue glow on a lit
    // sheet of paper in the prison cell; not an AMD-only fault.
    if (was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;
    // And the bluer kind of it (blue over 2.5x green and over red): left as
    // a faint violet by the line above. The sky's light keeps green above
    // 0.4x blue, sunsets keep blue low, so neither is touched.
    if (was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;
    // What the program left counts as far as it can be true: the sky's light
    // outdoors, not the blocks of other memory.
    float top = max(dot(found, LUMA) * most, 1e-6);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    float3 now = max(was, found);
    light[p] = pack(now);
    if (once > 0.0) {
        // At the places the next keep reads, the share of the light that is
        // the title's own.
        float2 gc = (float2(p) + 0.5) * inv_size * float2(CX, CY);
        uint2 cell = min(uint2(gc), uint2(CX - 1, CY - 1));
        uint2 k = min(uint2((gc - float2(cell)) * 5.0), uint2(4, 4));
        uint2 q = uint2((float2(cell) + (float2(k) + 0.5) / 5.0) * size / float2(CX, CY));
        if (q.x == uint(p.x) && q.y == uint(p.y)) {
            float share = dot(was, LUMA) / max(dot(now, LUMA), 1e-6);
            cells[SHARES + (cell.y * CX + cell.x) * 25 + k.y * 5 + k.x] = float4(share, 1.0, 0.0, 0.0);
        }
    }
}
#endif
"#;

/// Bytes of the cells' buffer (including `STAMP` and `STAMP_NEEDED`) and of the points'
/// (64 bytes = 4 `float4`s per `160x90` point: 3 RGB directional harmonics + cached depth).
const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 1 + 25 * CELLS + 2) * 16;
const POINT_BYTES: u64 = 160 * 90 * 64;

struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    air: ID3D12PipelineState,
    reflect: ID3D12PipelineState,
    cells: ID3D12Resource,
    points: ID3D12Resource,
    cells_va: u64,
    points_va: u64,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device, buffer: impl Fn(u64) -> Option<ID3D12Resource>) -> windows::core::Result<Pass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(&format!("#define {part}\n{SOURCE}"), entry, s!("cs_5_1"))?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let air = pipeline("AIR", s!("clear_air"))?;
    let reflect = pipeline("REFLECT", s!("reflect_light"))?;
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    let cells = made(CELL_BYTES)?;
    let points = made(POINT_BYTES)?;
    // SAFETY: live committed UAV buffers just created above.
    let (cells_va, points_va) = unsafe { (cells.GetGPUVirtualAddress(), points.GetGPUVirtualAddress()) };
    Ok(Pass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        raise,
        air,
        reflect,
        cells,
        points,
        cells_va,
        points_va,
    })
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make(&host.device, |bytes| host.uav_buffer(bytes))
            .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
            .ok()
    })
    .as_ref()
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

fn uav_barrier_for(list: &ID3D12GraphicsCommandList, resource: &ID3D12Resource) {
    let mut barriers = [D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
            }),
        },
    }];
    // SAFETY: an open list; we initialized `Anonymous.UAV.pResource` above and drop it after.
    unsafe {
        list.ResourceBarrier(&barriers);
        std::mem::ManuallyDrop::drop(&mut (*barriers[0].Anonymous.UAV).pResource);
    }
}

fn uav_barrier_two(list: &ID3D12GraphicsCommandList, a: &ID3D12Resource, b: &ID3D12Resource) {
    let make = |resource: &ID3D12Resource| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
            }),
        },
    };
    let mut barriers = [make(a), make(b)];
    // SAFETY: an open list; both `Anonymous.UAV.pResource` entries are initialized above and dropped after.
    unsafe {
        list.ResourceBarrier(&barriers);
        for barrier in &mut barriers {
            std::mem::ManuallyDrop::drop(&mut (*barrier.Anonymous.UAV).pResource);
        }
    }
}

/// Builds a borrowed stage-scoped `COMPUTE -> COMPUTE` (`UAV -> UAV`) Enhanced
/// Buffer Barrier for `ambient`'s internal `cells`/`points` buffers.
#[inline]
fn enhanced_buffer_uav(resource: &ID3D12Resource) -> D3D12_BUFFER_BARRIER {
    D3D12_BUFFER_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        // SAFETY: borrowed COM pointer kept live by `resource` through `Barrier`;
        // `ManuallyDrop` ensures it is never released.
        pResource: std::mem::ManuallyDrop::new(Some(unsafe {
            std::mem::transmute_copy::<ID3D12Resource, ID3D12Resource>(resource)
        })),
        Offset: 0,
        Size: u64::MAX,
    }
}

/// Builds a borrowed Enhanced Texture Barrier for `views.image_resource`, which
/// is guaranteed to be in `UNORDERED_ACCESS` state/layout (never `UNDEFINED`,
/// preserving 100% of texel contents).
#[inline]
fn enhanced_texture_uav(
    resource: &ID3D12Resource,
    sync_after: D3D12_BARRIER_SYNC,
) -> D3D12_TEXTURE_BARRIER {
    D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        SyncAfter: sync_after,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        LayoutBefore: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        LayoutAfter: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        // SAFETY: borrowed COM pointer kept live by `resource` through `Barrier`;
        // `ManuallyDrop` ensures it is never released.
        pResource: std::mem::ManuallyDrop::new(Some(unsafe {
            std::mem::transmute_copy::<ID3D12Resource, ID3D12Resource>(resource)
        })),
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            NumMipLevels: 0,
            FirstArraySlice: 0,
            NumArraySlices: 0,
            FirstPlane: 0,
            NumPlanes: 0,
        },
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    }
}

/// Stage-scoped `COMPUTE -> COMPUTE` (`UAV -> UAV`) barrier on one internal buffer.
fn buffer_uav_barrier(
    list7: Option<&ID3D12GraphicsCommandList7>,
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
) {
    if let Some(l7) = list7 {
        let bb = enhanced_buffer_uav(resource);
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: &bb,
            },
        };
        // SAFETY: open command list; `bb` and `resource` stay live through `Barrier`.
        unsafe { l7.Barrier(&[group]) };
    } else {
        uav_barrier_for(list, resource);
    }
}

/// Stage-scoped `COMPUTE -> COMPUTE` (`UAV -> UAV`) barrier on two internal buffers
/// in a single `Barrier` call.
fn buffer_uav_barrier_two(
    list7: Option<&ID3D12GraphicsCommandList7>,
    list: &ID3D12GraphicsCommandList,
    a: &ID3D12Resource,
    b: &ID3D12Resource,
) {
    if let Some(l7) = list7 {
        let bbs = [enhanced_buffer_uav(a), enhanced_buffer_uav(b)];
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: 2,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: bbs.as_ptr(),
            },
        };
        // SAFETY: open command list; `bbs`, `a`, and `b` stay live through `Barrier`.
        unsafe { l7.Barrier(&[group]) };
    } else {
        uav_barrier_two(list, a, b);
    }
}

/// Stage-scoped `COMPUTE -> sync_after` (`UAV -> UAV`) barrier on `views.image_resource`
/// (in `LAYOUT_UNORDERED_ACCESS`), falling back to a stage-scoped global barrier if
/// `resource` is `None` or legacy `ResourceBarrier` when Enhanced Barriers are unavailable.
fn texture_uav_barrier(
    list7: Option<&ID3D12GraphicsCommandList7>,
    list: &ID3D12GraphicsCommandList,
    resource: Option<&ID3D12Resource>,
    sync_after: D3D12_BARRIER_SYNC,
) {
    if let Some(l7) = list7 {
        if let Some(res) = resource {
            let tb = enhanced_texture_uav(res, sync_after);
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pTextureBarriers: &tb,
                },
            };
            // SAFETY: open command list; `tb` and `res` stay live through `Barrier`.
            unsafe { l7.Barrier(&[group]) };
        } else {
            let gb = D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: sync_after,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            };
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: &gb,
                },
            };
            // SAFETY: open command list; `gb` stays live through `Barrier`.
            unsafe { l7.Barrier(&[group]) };
        }
    } else {
        match resource {
            Some(res) => uav_barrier_for(list, res),
            None => uav_barrier(list),
        }
    }
}

/// Combined Enhanced Barrier on `views.image_resource` (`COMPUTE -> sync_after_tex`,
/// `LAYOUT_UNORDERED_ACCESS -> LAYOUT_UNORDERED_ACCESS`) and an internal buffer
/// (`COMPUTE -> COMPUTE`, `UAV -> UAV`) emitted in ONE `Barrier` call.
fn texture_and_buffer_uav_barrier(
    list7: Option<&ID3D12GraphicsCommandList7>,
    list: &ID3D12GraphicsCommandList,
    texture: Option<&ID3D12Resource>,
    sync_after_tex: D3D12_BARRIER_SYNC,
    buffer: &ID3D12Resource,
) {
    if let Some(l7) = list7 {
        if let Some(tex) = texture {
            let tb = enhanced_texture_uav(tex, sync_after_tex);
            let bb = enhanced_buffer_uav(buffer);
            let groups = [
                D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_TEXTURE,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pTextureBarriers: &tb,
                    },
                },
                D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_BUFFER,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 {
                        pBufferBarriers: &bb,
                    },
                },
            ];
            // SAFETY: open command list; `tb`, `bb`, `tex`, and `buffer` stay live through `Barrier`.
            unsafe { l7.Barrier(&groups) };
        } else {
            let gb = D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: sync_after_tex,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            };
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: &gb,
                },
            };
            // SAFETY: open command list; `gb` stays live through `Barrier`.
            unsafe { l7.Barrier(&[group]) };
        }
    } else {
        match texture {
            Some(tex) => uav_barrier_two(list, tex, buffer),
            None => uav_barrier(list),
        }
    }
}

/// Queues a trailing stage-scoped `COMPUTE -> COMPUTE` (`UAV -> UAV`) barrier on
/// an internal buffer through `HostList`'s pending barrier batcher so it
/// coalesces with the title's next barrier (or flushes before the next GPU
/// command / list close).
fn queue_trailing_buffer_uav(list: &HostList, buffer: &ID3D12Resource) {
    let cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    list.request_enhanced_buffer(buffer, cs, cs, uav, uav);
}

/// Queues a trailing stage-scoped `COMPUTE -> sync_after` (`UAV -> UAV`) barrier
/// on `views.image_resource` through `HostList`'s pending barrier batcher:
/// - If the title immediately emits `Transition(image, UAV -> SRV)`, the batcher
///   subsumes and drops this UAV barrier completely (eliminating a full GPU stall).
/// - If a subsequent pass consumes the image directly as a UAV without a
///   transition, `before_gpu_work()` flushes this barrier automatically.
fn queue_trailing_texture_uav(
    list: &HostList,
    texture: Option<&ID3D12Resource>,
    sync_after: D3D12_BARRIER_SYNC,
) {
    let cs = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    if let Some(res) = texture {
        list.request_enhanced_texture_uav(res, cs, sync_after.0 as u32);
    } else {
        let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
        list.mark_uav_dirty_stage(cs);
        list.request_enhanced_global(cs, sync_after.0 as u32, uav, uav);
    }
}

/// Key identifying one command-list recording's `place` + `gather` result.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct GatherKey {
    list_gen: u64,
    stamp_frame: u32,
    depth_resource: usize,
    depth_size: [u32; 2],
}

/// Fixed-size ring cache of active command-list recordings (`HostList::epoch >> 32`)
/// that have already recorded `place` + `gather` in exact sequential GPU order,
/// avoiding redundant `place` + barrier + `gather` dispatches when multiple
/// `Miss` / `Resolve` passes execute within the same `HostList`.
struct GatherCache {
    entries: [GatherKey; 16],
    next: usize,
}

impl GatherCache {
    const fn new() -> Self {
        Self {
            entries: [GatherKey {
                list_gen: 0,
                stamp_frame: 0,
                depth_resource: 0,
                depth_size: [0, 0],
            }; 16],
            next: 0,
        }
    }

    fn contains(&self, key: GatherKey) -> bool {
        key.list_gen != 0
            && key.stamp_frame != 0
            && key.depth_resource != 0
            && self.entries.contains(&key)
    }

    /// Records the latest `place` + `gather` key for `key.list_gen`, replacing
    /// any earlier entry for that same command list so switching depth buffers
    /// within one list never produces a stale hit.
    fn record(&mut self, key: GatherKey) {
        if key.list_gen == 0 || key.stamp_frame == 0 || key.depth_resource == 0 {
            return;
        }
        if let Some(slot) = self.entries.iter_mut().find(|e| e.list_gen == key.list_gen) {
            *slot = key;
            return;
        }
        let idx = self.next;
        self.entries[idx] = key;
        self.next = (idx + 1) % self.entries.len();
    }

    /// Invalidates `list_gen` after `Role::Radiance` updates `cells` and clears `STAMP`.
    fn invalidate(&mut self, list_gen: u64) {
        if list_gen == 0 {
            return;
        }
        for slot in &mut self.entries {
            if slot.list_gen == list_gen {
                *slot = GatherKey::default();
            }
        }
    }
}

static GATHER_CACHE: Mutex<GatherCache> = Mutex::new(GatherCache::new());

/// Whether the light of a frame has been kept: the estimate has something
/// to begin with.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What the passes read and write, as views in the heap the list has set.
pub(crate) struct Views<'a> {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// Host resource backing `image`, for targeted UAV barriers instead of
    /// full-GPU stalls (`pResource = None`).
    pub(crate) image_resource: Option<&'a ID3D12Resource>,
    /// The scene's depth, for [`Role::Resolve`].
    pub(crate) depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// Identity (raw host `ID3D12Resource` pointer) of the depth texture, used
    /// in the GPU-side `STAMP` dedup key so passes sharing the same frame and
    /// depth buffer reuse `points` without racing across parallel list workers.
    pub(crate) depth_resource: usize,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
    /// The size of the depth (the image's but for [`Role::Miss`]).
    pub(crate) depth_size: [u32; 2],
}

/// For the line every ten seconds: what the stand-in for reflections did.
struct Said {
    /// Dispatches of the miss program it followed, frames they were in,
    /// and those it left as they were: of water, and before a frame's
    /// light was kept (or no tables).
    ran: AtomicU64,
    frames: AtomicU64,
    water: AtomicU64,
    not_ready: AtomicU64,
    last_frame: AtomicU64,
    /// Bit 0 opaque surfaces, 1 alpha, 2 water, 3 others.
    layers: AtomicU64,
}

static SAID_MISS: Said = Said {
    ran: AtomicU64::new(0),
    frames: AtomicU64::new(0),
    water: AtomicU64::new(0),
    not_ready: AtomicU64::new(0),
    last_frame: AtomicU64::new(u64::MAX),
    layers: AtomicU64::new(0),
};

/// What came of a dispatch of the miss program, counted for the line.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum MissNote {
    Ran(u32),
    Water,
    NotReady,
}

/// Counts what came of a dispatch of the miss program; every ten seconds an
/// info line says it, so a run shows that the stand-in ran and where.
pub(crate) fn note_miss(note: MissNote) {
    use AtomicOrdering::Relaxed;
    if specular().is_none() {
        return;
    }
    let s = &SAID_MISS;
    match note {
        MissNote::Ran(layer) => {
            s.ran.fetch_add(1, Relaxed);
            s.layers.fetch_or(1 << layer.min(3), Relaxed);
            let frame = crate::frame::current();
            if s.last_frame.swap(frame, Relaxed) != frame {
                s.frames.fetch_add(1, Relaxed);
            }
        }
        MissNote::Water => {
            s.water.fetch_add(1, Relaxed);
        }
        MissNote::NotReady => {
            s.not_ready.fetch_add(1, Relaxed);
        }
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(since) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(since).as_secs_f32() < 10.0 {
        return;
    }
    *last = Some(now);
    let layers = s.layers.swap(0, Relaxed);
    let named: Vec<&str> = [(1, "opaque"), (2, "alpha"), (4, "water"), (8, "other")]
        .iter()
        .filter(|(bit, _)| layers & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    let Specular { share, sky } = specular().unwrap_or(Specular { share: 0.0, sky: 0.0 });
    tracing::info!(
        "a stand-in for reflections (PORTSIDE_AMBIENT_SPECULAR={share},{sky}) in the last {:.0} s: \
         {} frames, {} dispatches of CS_RayMiss followed (surfaces: {}), each by an estimate along \
         the reflected direction put in right after it (before CS_ResolveScreenSpace); {} of water or the alpha layer \
         and {} before a frame's light was kept left as the title had them",
        now.duration_since(since).as_secs_f32(),
        s.frames.swap(0, Relaxed),
        s.ran.swap(0, Relaxed),
        if named.is_empty() { "none".to_owned() } else { named.join(", ") },
        s.water.swap(0, Relaxed),
        s.not_ready.swap(0, Relaxed),
    );
}

/// After the title's program of that role, in `list` with the program's view
/// heap set. Replaces the list's compute root signature and pipeline; false
/// if it recorded nothing.
pub(crate) fn after(list: &HostList, role: Role, views: &Views<'_>) -> bool {
    use std::sync::atomic::Ordering;
    let Some(pass) = pass() else {
        return false;
    };
    // The share of the estimate, and the constant (for reflections: the
    // share of the title's sky kept); the keep runs for either stand-in.
    let (level, constant) = match (role, set(), specular()) {
        (Role::Miss, _, Some(s)) => (s.share, s.sky),
        (Role::Miss, _, None) => return false,
        (Role::Radiance, Set::Off, Some(_)) => (0.0, 0.0),
        (_, Set::Off, _) => return false,
        (_, Set::Estimate(level), _) => (level, 0.0f32),
        (_, Set::Constant(level), _) => (0.0, level),
    };
    let estimate = role == Role::Miss || constant == 0.0;
    if role != Role::Radiance && estimate && !KEPT.load(Ordering::Acquire) {
        if role == Role::Miss {
            note_miss(MissNote::NotReady);
        }
        return false;
    }
    if role == Role::Air && (constant > 0.0 || air() == 0.0) {
        return false;
    }
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.load(Ordering::Relaxed) < 5 && SAID.fetch_add(1, Ordering::Relaxed) < 5 {
        tracing::info!(?role, size = ?views.size, level, constant, "a stand-in for the indirect light");
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let use_dedup = dedup();
    let frame_stamp = if use_dedup {
        non_zero_stamp(crate::host::present_seq())
    } else {
        0
    };
    let list_gen = list.epoch() >> 32;
    let needs_gather = role == Role::Miss || (role == Role::Resolve && constant == 0.0);
    let gather_key = GatherKey {
        list_gen,
        stamp_frame: frame_stamp,
        depth_resource: views.depth_resource,
        depth_size: views.depth_size,
    };
    // Intra-list CPU deduplication: commands in a single `HostList` execute in
    // strict sequential GPU order with no other command list interleaving.
    // When this exact list recording has already run `place` + `gather` for
    // the same `(frame, depth_resource, depth_size)` (with no `Role::Radiance`
    // in between), skip `place`, `buffer_uav_barrier_two`, `gather`, and the
    // redundant `STAMP` write completely.
    let intra_skip = if use_dedup && needs_gather {
        GATHER_CACHE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(gather_key)
    } else {
        false
    };
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; 14];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.depth_size[0];
    words[7] = views.depth_size[1];
    words[8] = 0.04f32.to_bits();
    words[9] = 4.0f32.to_bits();
    words[10] = air().to_bits();
    words[11] = if once() { 1.0f32 } else { 0.0 }.to_bits();
    words[12] = if use_dedup && !intra_skip { frame_stamp } else { 0 };
    words[13] = if use_dedup && !intra_skip {
        depth_stamp(views.depth_resource)
    } else {
        0
    };
    let l = &list.list;
    let list7 = if list.enhanced_barriers_on() {
        list.list7()
    } else {
        None
    };
    list.before_gpu_work();
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so `views.image_resource` is in
    // `UNORDERED_ACCESS` (`D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS`); `cells`
    // and `points` are internal UAV buffers kept alive by `list`.
    unsafe {
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 14, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.depth);
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells_va);
        l.SetComputeRootUnorderedAccessView(4, pass.points_va);
        match role {
            Role::Radiance => {
                // Wait for title's CS write to `views.image` and any prior read of `pass.cells`.
                texture_and_buffer_uav_barrier(
                    list7,
                    l,
                    views.image_resource,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    &pass.cells,
                );
                l.SetPipelineState(&pass.keep);
                l.Dispatch(8, 9, 1);
                buffer_uav_barrier(list7, l, &pass.cells);
                l.SetPipelineState(&pass.mean);
                l.Dispatch(1, 1, 1);
                KEPT.store(true, Ordering::Release);
            }
            Role::Air => {
                texture_uav_barrier(
                    list7,
                    l,
                    views.image_resource,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                );
                l.SetPipelineState(&pass.air);
                l.Dispatch(
                    views.size[0].div_ceil(8),
                    views.size[1].div_ceil(8),
                    views.slices.div_ceil(8),
                );
            }
            Role::Resolve => {
                if constant == 0.0 && !intra_skip {
                    // `place` and `gather` do not read `views.image`, so they overlap
                    // with the title's `TemporalResolve` and synchronize both `points`
                    // and `views.image` in one combined Enhanced Barrier before `raise`.
                    l.SetPipelineState(&pass.place);
                    l.Dispatch(8, 9, 1);
                    buffer_uav_barrier_two(list7, l, &pass.cells, &pass.points);
                    l.SetPipelineState(&pass.gather);
                    // `[numthreads(32, 4, 1)]`: 32 points/group in X x 90 rows = 450 groups
                    // (exact 160x90 coverage with 4-way split-K reduction, zero inactive threads).
                    l.Dispatch(160 / 32, 90, 1);
                    texture_and_buffer_uav_barrier(
                        list7,
                        l,
                        views.image_resource,
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        &pass.points,
                    );
                } else {
                    texture_uav_barrier(
                        list7,
                        l,
                        views.image_resource,
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    );
                }
                l.SetPipelineState(&pass.raise);
                l.Dispatch(
                    views.size[0].div_ceil(8),
                    views.size[1].div_ceil(8),
                    1,
                );
            }
            Role::Miss => {
                if !intra_skip {
                    // `place` and `gather` do not read `views.image`, overlapping with
                    // `CS_RayMiss` before one combined barrier on `views.image` + `points`.
                    l.SetPipelineState(&pass.place);
                    l.Dispatch(8, 9, 1);
                    buffer_uav_barrier_two(list7, l, &pass.cells, &pass.points);
                    l.SetPipelineState(&pass.gather);
                    // `[numthreads(32, 4, 1)]`: 32 points/group in X x 90 rows = 450 groups
                    // (exact 160x90 coverage with 4-way split-K reduction, zero inactive threads).
                    l.Dispatch(160 / 32, 90, 1);
                    texture_and_buffer_uav_barrier(
                        list7,
                        l,
                        views.image_resource,
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        &pass.points,
                    );
                } else {
                    texture_uav_barrier(
                        list7,
                        l,
                        views.image_resource,
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    );
                }
                l.SetPipelineState(&pass.reflect);
                l.Dispatch(
                    views.size[0].div_ceil(8),
                    views.size[1].div_ceil(8),
                    1,
                );
            }
        }
    }
    // Queue trailing barriers lazily through `HostList`'s batcher so subsequent
    // whole-resource `UAV -> SRV` transitions subsume and drop them completely,
    // while direct UAV consumers coalesce or flush them automatically.
    match role {
        Role::Radiance => {
            if use_dedup {
                GATHER_CACHE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .invalidate(list_gen);
            }
            queue_trailing_buffer_uav(list, &pass.cells);
        }
        Role::Air => {
            queue_trailing_texture_uav(list, views.image_resource, D3D12_BARRIER_SYNC_ALL_SHADING);
        }
        Role::Resolve => {
            queue_trailing_texture_uav(list, views.image_resource, D3D12_BARRIER_SYNC_ALL_SHADING);
            let wrote_stamp = constant == 0.0 && use_dedup && !intra_skip;
            if wrote_stamp {
                GATHER_CACHE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record(gather_key);
            }
            if wrote_stamp || once() {
                queue_trailing_buffer_uav(list, &pass.cells);
            }
        }
        Role::Miss => {
            // `CS_ResolveScreenSpace` (compute UAV write) follows `CS_RayMiss`,
            // while any downstream PS read requires a `UAV -> SRV` transition
            // (which subsumes this barrier). Keeping `COMPUTE_SHADING` avoids
            // stalling graphics stages across the reflection miss pass.
            queue_trailing_texture_uav(
                list,
                views.image_resource,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            );
            if use_dedup && !intra_skip {
                GATHER_CACHE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .record(gather_key);
                queue_trailing_buffer_uav(list, &pass.cells);
            }
        }
    }
    list.mark_uav_dirty_stage(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8));
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3));
        assert_eq!(parse("constant:nan"), Set::Off);
    }

    #[test]
    fn specular_settings() {
        assert_eq!(parse_specular(""), None);
        assert_eq!(parse_specular("0"), None);
        assert_eq!(parse_specular("off"), None);
        assert_eq!(parse_specular("1"), Some(Specular { share: 1.0, sky: 0.0 }));
        assert_eq!(parse_specular("0.6, 0.25"), Some(Specular { share: 0.6, sky: 0.25 }));
        assert_eq!(parse_specular("0.6,7"), Some(Specular { share: 0.6, sky: 1.0 }));
        assert_eq!(parse_specular("0.6,x"), Some(Specular { share: 0.6, sky: 0.0 }));
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."), Some(Role::Resolve));
        assert_eq!(role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."), Some(Role::Radiance));
        assert_eq!(role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"), Some(Role::Air));
        assert_eq!(role(b"CS_TemporalResolve"), None);
        assert_eq!(role(b"..CS_RayMiss_de6b91a6_Wrapped.."), Some(Role::Miss));
        assert_eq!(role(b"..CS_RayMiss_Volumetrics_3c5d8c00_Wrapped.."), None);
        assert_eq!(role(b"..CS_ScreenProbe_RayMiss_80a88544_Wrapped.."), None);
    }

    /// The keep and raise as they act on the light, frame after frame, for
    /// surfaces that send out `a` of the light they get and the title's own
    /// light `title` on each (`PORTSIDE_AMBIENT_ONCE`'s model): the light it
    /// settles at on each surface.
    fn settle(level: f32, a: f32, title: &[f32], once: bool) -> Vec<f32> {
        let mut light = title.to_vec();
        let mut share = vec![1.0f32; title.len()];
        for _ in 0..500 {
            // Keep: what the surfaces sent out (the frame before), counted by
            // the share of the title's own light there with `once`.
            let sent: f32 = light
                .iter()
                .zip(&share)
                .map(|(l, s)| a * l * if once { *s } else { 1.0 })
                .sum::<f32>()
                / title.len() as f32;
            // Raise: never below the title's own light.
            for (i, t) in title.iter().enumerate() {
                light[i] = t.max(level * sent);
                share[i] = t / light[i].max(1e-6);
            }
        }
        light
    }

    /// Without it the stand-in's own light comes back to it: a lit wall and a
    /// dark one settle at `level a t / 2 / (1 - level a / 2)` on the dark one,
    /// a third more than one bounce at walls that send out 0.6, three
    /// quarters more at 0.9. With it, one bounce of the title's light.
    #[test]
    fn once_is_one_bounce_of_the_titles_light() {
        for a in [0.6f32, 0.9] {
            let one_bounce = 0.8 * a * 1.0 / 2.0;
            let fed = settle(0.8, a, &[1.0, 0.0], false)[1];
            let once = settle(0.8, a, &[1.0, 0.0], true)[1];
            assert!(
                (fed - one_bounce / (1.0 - 0.8 * a / 2.0)).abs() < 1e-4,
                "a={a}: fed back {fed}"
            );
            assert!((once - one_bounce).abs() < 1e-4, "a={a}: once {once}");
            assert!(fed > 1.3 * once);
        }
        // Where the title's light is above the estimate nothing changes.
        assert_eq!(settle(0.8, 0.6, &[1.0, 1.0], true), vec![1.0, 1.0]);
    }

    /// The passes compile with the system's compiler and the host takes them.
    #[test]
    fn the_passes_build() {
        let Some(host) = host() else {
            return;
        };
        make(&host.device, |bytes| host.uav_buffer(bytes)).expect("the passes");
    }

    #[test]
    fn stamp_helpers_never_produce_zero_frame_stamp() {
        for seq in [0u64, 1, 2, u64::from(u32::MAX - 2), u64::from(u32::MAX - 1), u64::from(u32::MAX), 1u64 << 40] {
            assert_ne!(non_zero_stamp(seq), 0, "seq={seq} must produce non-zero stamp");
        }
        assert_ne!(non_zero_stamp(0u64), non_zero_stamp(1u64));
        assert_ne!(depth_stamp(0x1234_5678_9abc_def0), depth_stamp(0x1234_5678_9abc_def1));
    }

    #[test]
    fn intra_list_gather_cache_deduplicates_and_invalidates_cleanly() {
        let mut cache = GatherCache::new();
        let k1 = GatherKey {
            list_gen: 7,
            stamp_frame: 11,
            depth_resource: 0x1000,
            depth_size: [1920, 1080],
        };
        assert!(!cache.contains(k1));
        cache.record(k1);
        assert!(cache.contains(k1));

        // Different list recording, frame stamp, depth resource, or size must miss.
        assert!(!cache.contains(GatherKey { list_gen: 8, ..k1 }));
        assert!(!cache.contains(GatherKey { stamp_frame: 12, ..k1 }));
        assert!(!cache.contains(GatherKey { depth_resource: 0x2000, ..k1 }));
        assert!(!cache.contains(GatherKey { depth_size: [1280, 720], ..k1 }));

        // Switching depth buffer within the same list overwrites its slot so
        // switching back to `k1` does not read stale `points`.
        let k1_other_depth = GatherKey { depth_resource: 0x2000, ..k1 };
        cache.record(k1_other_depth);
        assert!(!cache.contains(k1));
        assert!(cache.contains(k1_other_depth));

        // Invalidating `list_gen` clears only that list's entry.
        let k2 = GatherKey { list_gen: 9, ..k1 };
        cache.record(k2);
        cache.invalidate(7);
        assert!(!cache.contains(k1_other_depth));
        assert!(cache.contains(k2));

        // Zero sentinels are never cached or matched.
        let zero_gen = GatherKey { list_gen: 0, ..k1 };
        cache.record(zero_gen);
        assert!(!cache.contains(zero_gen));
    }

    #[test]
    fn r9g9b9e5_fast_pack_unpack_matches_reference() {
        let unpack_ref = |v: u32| -> [f32; 3] {
            let s = ((v >> 27) as f32 - 24.0).exp2();
            [(v & 511) as f32 * s, ((v >> 9) & 511) as f32 * s, ((v >> 18) & 511) as f32 * s]
        };
        let unpack_fast = |v: u32| -> [f32; 3] {
            let s = f32::from_bits(((v >> 27) + 103) << 23);
            [(v & 511) as f32 * s, ((v >> 9) & 511) as f32 * s, ((v >> 18) & 511) as f32 * s]
        };
        for e in 0u32..32 {
            let packed = (e << 27) | (317 << 18) | (129 << 9) | 511;
            let a = unpack_ref(packed);
            let b = unpack_fast(packed);
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "unpack mismatch at e={e}");
        }

        let pack_ref = |c: [f32; 3]| -> u32 {
            let c = c.map(|v| v.clamp(0.0, 65408.0));
            let top = c[0].max(c[1].max(c[2]));
            let mut e = (top.max(1e-9).log2().floor() as i32 + 16).clamp(0, 31);
            let mut scale = (24 - e) as f32;
            scale = scale.exp2();
            if top * scale >= 511.5 {
                e = (e + 1).min(31);
                scale = ((24 - e) as f32).exp2();
            }
            let m = c.map(|v| ((v * scale + 0.5) as u32).min(511));
            m[0] | (m[1] << 9) | (m[2] << 18) | ((e as u32) << 27)
        };
        let pack_fast = |c: [f32; 3]| -> u32 {
            let c = c.map(|v| v.clamp(0.0, 65408.0));
            let top = c[0].max(c[1].max(c[2]));
            let mut e = ((top.max(1e-9).to_bits() >> 23) as i32 - 111).clamp(0, 31);
            let mut scale = f32::from_bits(((151 - e) as u32) << 23);
            let bump = i32::from(top * scale >= 511.5);
            e = (e + bump).min(31);
            scale = f32::from_bits(((151 - e) as u32) << 23);
            let m = c.map(|v| ((v * scale + 0.5) as u32).min(511));
            m[0] | (m[1] << 9) | (m[2] << 18) | ((e as u32) << 27)
        };

        let samples: &[[f32; 3]] = &[
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 1e-10],
            [1e-9, 1e-9, 1e-9],
            [511.5 * (-24.0f32).exp2(), 0.0, 0.0],
            [(-16.0f32).exp2(), 0.0, 0.0],
            [0.123, 0.456, 0.789],
            [0.999_999_94, 0.5, 0.25],
            [1.0, 1.0, 1.0],
            [1.998_437_5, 1.5, 0.1],
            [2.0, 4.0, 8.0],
            [65408.0, 32704.0, 16352.0],
            [100_000.0, 50_000.0, 0.0],
        ];
        for &rgb in samples {
            assert_eq!(pack_fast(rgb), pack_ref(rgb), "pack mismatch for {rgb:?}");
        }
    }

    #[test]
    fn analytical_normal_matches_cross_product() {
        let size = [1920.0f32, 1080.0];
        let tan_y = 0.45f32;
        let inv_size2 = [2.0 / size[0], 2.0 / size[1]];
        let proj = [tan_y * size[0] / size[1], -tan_y];
        let step_x = (2.0 * tan_y) / size[1];

        let pos = |px: i32, py: i32, z: f32| -> [f32; 3] {
            let ndc_x = (px as f32 + 0.5) * inv_size2[0] - 1.0;
            let ndc_y = (py as f32 + 0.5) * inv_size2[1] - 1.0;
            [ndc_x * proj[0] * z, ndc_y * proj[1] * z, z]
        };
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let cross = |a: [f32; 3], b: [f32; 3]| {
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        };
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let norm = |a: [f32; 3]| {
            let inv = dot(a, a).sqrt().recip();
            [a[0] * inv, a[1] * inv, a[2] * inv]
        };

        let cases = [
            (0, 0, 1.5f32, 1.48, 1.55, 1.51, 1.45),
            (960, 540, 10.0, 9.9, 12.0, 10.2, 9.95),
            (1919, 1079, 50.0, 50.1, 49.5, 49.9, 55.0),
            (320, 810, 0.5, 0.52, 0.49, 0.48, 0.51),
        ];
        for (px, py, zc, zl, zr, zu, zd) in cases {
            let c = pos(px, py, zc);
            let l = pos(px - 1, py, zl);
            let r = pos(px + 1, py, zr);
            let u = pos(px, py - 1, zu);
            let d = pos(px, py + 1, zd);
            let dx = if (zl - zc).abs() < (zr - zc).abs() { sub(c, l) } else { sub(r, c) };
            let dy = if (zu - zc).abs() < (zd - zc).abs() { sub(c, u) } else { sub(d, c) };
            let cr = cross(dy, dx);
            let mut n_ref = norm([cr[0], cr[1], cr[2] - 1e-9]);
            if dot(n_ref, c) > 0.0 {
                n_ref = [-n_ref[0], -n_ref[1], -n_ref[2]];
            }

            let ray_cx = (px as f32 + 0.5) * step_x - proj[0];
            let ray_cy = (py as f32 + 0.5) * -step_x - proj[1];
            let use_l = (zl - zc).abs() < (zr - zc).abs();
            let sx = step_x * if use_l { zl } else { zr };
            let dzx = if use_l { zc - zl } else { zr - zc };
            let use_u = (zu - zc).abs() < (zd - zc).abs();
            let sy = -step_x * if use_u { zu } else { zd };
            let dzy = if use_u { zc - zu } else { zd - zc };
            let nx = sy * dzx;
            let ny = sx * dzy;
            let nz = -ray_cx * nx - ray_cy * ny - sx * sy;
            let mut n_fast = norm([nx, ny, nz - 1e-9]);
            if dot(n_fast, c) > 0.0 {
                n_fast = [-n_fast[0], -n_fast[1], -n_fast[2]];
            }

            assert!(
                dot(n_ref, n_fast) > 0.999_99,
                "normal mismatch at ({px},{py}): ref={n_ref:?} fast={n_fast:?}"
            );
        }
    }

    #[test]
    fn split_k_gather_covers_all_points_and_cells_once() {
        let mut pts = vec![0u32; 160 * 90];
        for gy in 0..90usize {
            for gx in 0..(160 / 32) {
                for lane in 0..32usize {
                    let px = gx * 32 + lane;
                    let py = gy;
                    pts[py * 160 + px] += 1;
                }
            }
        }
        assert!(pts.iter().all(|&c| c == 1), "each of the 160x90 points must be written once");

        let mut cells_hit = vec![0u32; 64 * 36];
        for base in (0..(64 * 36)).step_by(256) {
            for sub in 0..4usize {
                let sub_off = sub * 64;
                for k in (0..64usize).step_by(4) {
                    for j in 0..4usize {
                        cells_hit[base + sub_off + k + j] += 1;
                    }
                }
            }
        }
        assert!(
            cells_hit.iter().all(|&c| c == 1),
            "every cell 0..2303 must be accumulated exactly once across the 4 split-K warps"
        );
    }

    #[test]
    fn shared_points_tile_bounds_contain_all_bilinear_taps() {
        for (width, height) in [(1920u32, 1080u32), (1280, 720), (2560, 1440), (3840, 2160), (960, 540)] {
            let inv_w = 1.0f32 / width as f32;
            let inv_h = 1.0f32 / height as f32;
            let gs_x = 160.0f32 * inv_w;
            let gs_y = 90.0f32 * inv_h;

            // Verify `raise` 8x8 tiles (with worst-case dither in [-0.25, +0.25)).
            for gy in 0..height.div_ceil(8) {
                for gx in 0..width.div_ceil(8) {
                    let bx = (gx * 8) as i32;
                    let by = (gy * 8) as i32;
                    let q0x = (((bx as f32 + 0.5) * gs_x - 0.7501).floor() as i32).clamp(0, 159);
                    let q0y = (((by as f32 + 0.5) * gs_y - 0.7501).floor() as i32).clamp(0, 89);
                    let q1x = ((((bx + 7) as f32 + 0.5) * gs_x - 0.2499).floor() as i32 + 1).clamp(0, 159);
                    let q1y = ((((by + 7) as f32 + 0.5) * gs_y - 0.2499).floor() as i32 + 1).clamp(0, 89);
                    assert!(q1x - q0x < 4 && q1y - q0y < 4, "raise tile {gx},{gy} at {width}x{height} exceeds 4x4");
                    for ly in [0, 7] {
                        for lx in [0, 7] {
                            let px = bx + lx;
                            let py = by + ly;
                            for noise in [0.0f32, 0.999_999] {
                                let g0x = ((px as f32 + 0.5) * gs_x - 0.5 + (noise - 0.5) * 0.5).floor() as i32;
                                let g0y = ((py as f32 + 0.5) * gs_y - 0.5 + (noise - 0.5) * 0.5).floor() as i32;
                                for k in 0..4 {
                                    let qx = (g0x + (k & 1)).clamp(0, 159);
                                    let qy = (g0y + (k >> 1)).clamp(0, 89);
                                    assert!((0..4).contains(&(qx - q0x)), "raise qx out of tile");
                                    assert!((0..4).contains(&(qy - q0y)), "raise qy out of tile");
                                }
                            }
                        }
                    }
                }
            }

            // Verify `reflect_light` half-res 8x8 tiles (no dither, 2x full-res span).
            let rw = width / 2;
            let rh = height / 2;
            if width == rw * 2 && height == rh * 2 {
                for gy in 0..rh.div_ceil(8) {
                    for gx in 0..rw.div_ceil(8) {
                        let bx = (gx * 8) as i32 * 2 + 1;
                        let by = (gy * 8) as i32 * 2 + 1;
                        let q0x = (((bx as f32 + 0.5) * gs_x - 0.5001).floor() as i32).clamp(0, 159);
                        let q0y = (((by as f32 + 0.5) * gs_y - 0.5001).floor() as i32).clamp(0, 89);
                        let q1x = ((((bx + 14) as f32 + 0.5) * gs_x - 0.4999).floor() as i32 + 1).clamp(0, 159);
                        let q1y = ((((by + 14) as f32 + 0.5) * gs_y - 0.4999).floor() as i32 + 1).clamp(0, 89);
                        if width >= 1280 {
                            assert!(
                                q1x - q0x < 4 && q1y - q0y < 4,
                                "reflect tile {gx},{gy} at {width}x{height} exceeds 4x4"
                            );
                        }
                        if q1x - q0x < 4 && q1y - q0y < 4 {
                            for ly in [0, 7] {
                                for lx in [0, 7] {
                                    let px = bx + lx * 2;
                                    let py = by + ly * 2;
                                    let g0x = ((px as f32 + 0.5) * gs_x - 0.5).floor() as i32;
                                    let g0y = ((py as f32 + 0.5) * gs_y - 0.5).floor() as i32;
                                    for k in 0..4 {
                                        let qx = (g0x + (k & 1)).clamp(0, 159);
                                        let qy = (g0y + (k >> 1)).clamp(0, 89);
                                        assert!((0..4).contains(&(qx - q0x)), "reflect qx out of tile");
                                        assert!((0..4).contains(&(qy - q0y)), "reflect qy out of tile");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
