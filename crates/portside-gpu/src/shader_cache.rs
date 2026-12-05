//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `portside-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use portside_pipeline::{Cache, Converter};
use portside_shader::emit::{HostShader, StaticSampler, UserData};
use portside_shader::resource::RootIndexedView;
use portside_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    #[cfg(windows)]
    crate::pipeline::samplers::use_folder(dir.with_file_name("pipelines"));
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Translator environment switches hashed into the on-disk shader cache key so
/// toggling any of them never serves stale DXIL.
const CACHE_ENV_VARS: &[&str] = &[
    "PORTSIDE_WAVE_WIDE",
    "PORTSIDE_WAVE_DEEP_SKIPS",
    "PORTSIDE_WAVE_KEEP_SKIPS",
    "PORTSIDE_WAVE_OWN_BITS",
    "PORTSIDE_WAVE_LOCAL",
    "PORTSIDE_F16_NEAREST",
    "PORTSIDE_FILTER_3D",
    "PORTSIDE_HELPER_OWN",
    "PORTSIDE_FIRSTLANE_OWN",
    "PORTSIDE_FIRST_HALF",
    "PORTSIDE_STRICT_JOINS",
    "PORTSIDE_MESH_OUTPUT_STRICT",
    "PORTSIDE_MESH_RUNTIME_COUNTS",
    "PORTSIDE_STATIC_LOOP_ELIDE",
    "PORTSIDE_RDNA_FLOAT",
    "PORTSIDE_LOOPS_WAVE",
    "PORTSIDE_BVH_FENCES",
    "PORTSIDE_BVH_SECOND_LOOK",
    "PORTSIDE_NOTE_STORES",
    "PORTSIDE_BVH_CULL_HUGE",
    "PORTSIDE_BVH_CULL_AT",
    "PORTSIDE_BVH_BOUNDS",
    "PORTSIDE_THREAD_TICKET",
    "PORTSIDE_LDS_LOOP_ATOMICS",
    "PORTSIDE_LDS_BOUNDS",
    "PORTSIDE_LDS_FIRST_INIT",
    "PORTSIDE_WAVE_SELECTIVE_SKIPS",
    "PORTSIDE_ROOT_SRV_DIRECT",
    "PORTSIDE_ROOT_VIEW_HEAP",
    "PORTSIDE_LEGACY_MUL_IEEE",
    "PORTSIDE_WARP_ATOMICS",
    "PORTSIDE_FLOAT_FAST",
    "PORTSIDE_NAN_SCRUB",
];

/// What identifies a translation beside its container: the translator
/// (the BLAKE3 of its sources, `build.rs`), the settings it runs with, and
/// what it was told of the host. Not our executable: a rebuild of anything
/// else used to translate every shader again.
fn build() -> [u8; 32] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        let limit = portside_shader::emit::loop_limit();
        if limit != portside_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "PORTSIDE_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = env!("PORTSIDE_TRANSLATOR").as_bytes().to_vec();
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(portside_shader::emit::group_sync());
        // So are the switches that pick the form of a wave64 program:
        // without them here a run with `PORTSIDE_WAVE_WIDE=0` was
        // served the translations an earlier run of the same
        // executable had cached with the switch unset.
        for name in CACHE_ENV_VARS {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            if let Some(value) = std::env::var_os(name) {
                bytes.extend_from_slice(value.as_encoded_bytes());
            }
            bytes.push(0);
        }
        // So is whether pixel programs keep the console's early depth test
        // (`PORTSIDE_EARLY_DEPTH=1`): only while it is on, so that the
        // translations cached without it are still served without it.
        if portside_shader::emit::early_depth() {
            tracing::info!(
                "PORTSIDE_EARLY_DEPTH=1: pixel programs whose console code tests depth before them get the host's early depth-stencil test"
            );
            bytes.extend_from_slice(b"PORTSIDE_EARLY_DEPTH=1");
            bytes.push(0);
        }
        // (`PORTSIDE_NAN_SCRUB` is keyed above with the others.)
        let scrub = portside_shader::emit::nan_scrub();
        if scrub != 0 {
            tracing::info!(
                ps = scrub & portside_shader::emit::scrub::PS != 0,
                uav = scrub & portside_shader::emit::scrub::UAV != 0,
                vs = scrub & portside_shader::emit::scrub::VS != 0,
                "PORTSIDE_NAN_SCRUB: translated programs write +0 for floats that are no finite number"
            );
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&portside_shader::emit::shader_opt().to_le_bytes());
        // And every `PORTSIDE_*` switch the translator reads, with its value: the
        // translator's own list, which its build script makes from its source, so a
        // switch never has to be added here by hand. A switch missing from the
        // list above was served what a run with it set otherwise had cached
        // (3 Dec: `PORTSIDE_ENTRY_LANES=0` got the translations with the entry
        // lanes; a diagnostics switch's translations, broken, were served to the
        // runs after it without the switch).
        bytes.extend_from_slice(&portside_shader::emit::translation_fingerprint());
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    for value in portside_shader::emit::host_settings() {
        hash.update(&value.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`portside shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    host_shader(container)?;
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| portside_shader::emit::translate(c).map_err(|e| e.to_string());
    let shader = match CACHE.get() {
        Some(cache) => cached(cache, &build(), container, translate),
        None => translate(container),
    }?;
    // Its static samplers into the list every process makes them from.
    #[cfg(windows)]
    crate::pipeline::samplers::know(&shader.static_samplers);
    Ok(shader)
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit; `translated`
/// retains the in-memory `HostShader` so a cache miss avoids re-reading and
/// decoding the just-written cache file from disk.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
    translated: std::sync::Mutex<Option<HostShader>>,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // Bumped for VSH2 (`HostShader::uses_resource_heap`) and for
        // `HostShader::table_cbv_computed`; the build fingerprint in the
        // input also versions translator changes.
        3
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        let encoded = encode(&shader);
        *self.translated.lock().unwrap_or_else(|e| e.into_inner()) = Some(shader);
        Ok(encoded)
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
        translated: std::sync::Mutex::new(None),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some(shader) = converter.translated.lock().unwrap_or_else(|e| e.into_inner()).take() {
            MISSES.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader translated and cached");
            return Ok(shader);
        }
        if let Some(shader) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH2";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.table_cbv_computed.len() as u32);
    out.extend(&s.table_cbv_computed);
    // (Last: a damaged flag is told from a whole entry.)
    out.push(u8::from(s.uses_resource_heap));
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let table_cbv_computed = r.list()?;
    let uses_resource_heap = match r.take(1)?[0] {
        0 => false,
        1 => true,
        _ => return None,
    };
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        uses_resource_heap,
        table_cbv_computed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            uses_resource_heap: true,
            table_cbv_computed: vec![4],
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH2 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail).is_err());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let mut s = shader();
        for flag in [true, false] {
            s.uses_resource_heap = flag;
            let bytes = encode(&s);
            assert_eq!(decode(&bytes), Some(s.clone()));
            assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
            assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
            let mut bad_bool = bytes.clone();
            *bad_bool.last_mut().unwrap() = 2;
            assert_eq!(decode(&bad_bool), None);
        }
        assert_eq!(decode(b"VSH0"), None);
        assert_eq!(decode(b"VSH1"), None);
    }

    #[test]
    fn cache_key_hashes_wave7_and_wave8_translator_switches() {
        for key in [
            "PORTSIDE_LEGACY_MUL_IEEE",
            "PORTSIDE_WARP_ATOMICS",
            "PORTSIDE_FLOAT_FAST",
            "PORTSIDE_LDS_FIRST_INIT",
        ] {
            assert!(CACHE_ENV_VARS.contains(&key), "missing shader cache key {key}");
        }
    }

    #[test]
    fn cache_key_hashes_the_nan_scrub_switch() {
        assert!(
            CACHE_ENV_VARS.contains(&"PORTSIDE_NAN_SCRUB"),
            "missing shader cache key PORTSIDE_NAN_SCRUB"
        );
    }

    #[test]
    fn cache_key_hashes_the_kept_skips_switch() {
        assert!(
            CACHE_ENV_VARS.contains(&"PORTSIDE_WAVE_KEEP_SKIPS"),
            "missing shader cache key PORTSIDE_WAVE_KEEP_SKIPS"
        );
    }

    #[test]
    fn cache_key_hashes_wave3_and_wave4_translator_switches() {
        for key in [
            "PORTSIDE_MESH_RUNTIME_COUNTS",
            "PORTSIDE_STATIC_LOOP_ELIDE",
            "PORTSIDE_RDNA_FLOAT",
            "PORTSIDE_LOOPS_WAVE",
        ] {
            assert!(CACHE_ENV_VARS.contains(&key), "missing shader cache key {key}");
        }
    }

    #[test]
    fn cache_key_hashes_root_view_switches_and_round_trips_user_root_views() {
        for key in [
            "PORTSIDE_WAVE_SELECTIVE_SKIPS",
            "PORTSIDE_ROOT_SRV_DIRECT",
            "PORTSIDE_ROOT_VIEW_HEAP",
        ] {
            assert!(CACHE_ENV_VARS.contains(&key), "missing shader cache key {key}");
        }
        let mut s = shader();
        // `USER_ROOT_SRV` (0x107) and `USER_ROOT_UAV` (0x108).
        s.user_data.push(UserData {
            index: 11,
            slot: 3,
            root: RootType::Other(0x107),
            dword: 0,
        });
        s.user_data.push(UserData {
            index: 12,
            slot: 4,
            root: RootType::Other(0x108),
            dword: 0,
        });
        let encoded = encode(&s);
        assert_eq!(decode(&encoded), Some(s));
    }
}
