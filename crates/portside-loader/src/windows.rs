//! Loading a prepared image as a real Windows module and binding it.

use std::collections::HashSet;
use std::ffi::{CString, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use anyhow::{Context, Result, bail};
use portside_pe::{ImageInfo, ImportSymbol};
use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW};
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

use crate::thunks::{ImportSite, ThunkBlock, UnimplementedPolicy};
use crate::{
    DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, ImportResolver, PreparedImage, Provenance, Resolution,
    prepare,
};

/// A title image mapped into this process. A clone names the same mapping
/// (no reference of its own): unload one copy only.
#[derive(Debug, Clone)]
pub struct LoadedImage {
    module: HMODULE,
    path: PathBuf,
    info: ImageInfo,
}

// SAFETY: HMODULE is a process-wide handle (the base address); using it from
// any thread is fine.
unsafe impl Send for LoadedImage {}
// SAFETY: as above; `LoadedImage` has no interior mutability.
unsafe impl Sync for LoadedImage {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingImport {
    pub dll: String,
    pub symbol: String,
}

/// Outcome of [`LoadedImage::bind_imports`].
#[derive(Debug, Default, Clone)]
pub struct BindReport {
    pub hle: usize,
    pub host: usize,
    pub title: usize,
    pub missing: Vec<MissingImport>,
}

/// Writes the prepared copy into `dir` and maps it with the Windows loader.
///
/// `dir` receives derived game data, so it must be outside the repository.
pub fn load(prepared: &PreparedImage, dir: &Path) -> Result<LoadedImage> {
    portside_core::ensure_outside_repo(dir)?;
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let path = dir.join(prepared.file_name());
    write_if_changed(&path, &prepared.bytes)?;

    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: `wide` is a NUL-terminated path. The image has no entry point
    // and no imports, so loading it runs no title code.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0) };
    if module.is_null() {
        bail!(
            "LoadLibraryExW({}) failed: {}{}",
            path.display(),
            std::io::Error::last_os_error(),
            if prepared.info.has_relocations {
                ""
            } else {
                " (image has no relocations; its preferred base may be taken)"
            }
        );
    }
    let loaded = LoadedImage {
        module,
        path,
        info: prepared.info.clone(),
    };
    // A DLL indexes its TLS properly; only an exe assumes index 0. When static
    // TLS redirection runs it folds load-time console-instruction patching into
    // its single RWX pass over executable sections; otherwise patch here (DLLs
    // and exes with TLS index 0 / no TLS).
    let mut console_patched = false;
    if !loaded.info.is_dll() {
        // SAFETY: just mapped, and no title code has run.
        (_, console_patched) = unsafe { crate::tls::redirect(loaded.base(), &loaded.info) }?;
    }
    if !console_patched {
        crate::console_insn::patch_image(loaded.base(), &loaded.info);
    }
    tracing::info!(
        base = format_args!("{:#x}", loaded.base()),
        preferred = format_args!("{:#x}", loaded.info.image_base),
        path = %loaded.path.display(),
        "image mapped"
    );
    crate::threads::mapped(&loaded);
    Ok(loaded)
}

/// Maps the DLLs the title ships in `title_dir` that `main` imports,
/// directly or through each other, in initialisation order (dependencies
/// first). Only DLL names `wanted` accepts are considered, so DLLs the host
/// or our runtime provide stay with them. Imports are not bound.
pub fn load_title_dlls(
    main: &ImageInfo,
    title_dir: &Path,
    cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    let dirs = (title_dir, cache_dir);
    map_imports(main, dirs, wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

/// Maps the DLL `name` from `title_dir` like [`load_title_dlls`] does, with
/// the title DLLs it imports (dependencies first, `name` last); empty if
/// `wanted` refuses it or the folder has no such file. For DLLs a title
/// loads itself; `wanted` must refuse those already mapped.
pub fn load_title_dll(
    name: &str,
    title_dir: &Path,
    cache_dir: &Path,
    wanted: &dyn Fn(&str) -> bool,
) -> Result<Vec<(String, LoadedImage)>> {
    let mut loaded = Vec::new();
    let dirs = (title_dir, cache_dir);
    map_dll(name, dirs, wanted, &mut HashSet::new(), &mut loaded)?;
    Ok(loaded)
}

fn map_imports(
    info: &ImageInfo,
    dirs: (&Path, &Path),
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    for module in info.imports.iter().chain(&info.delay_imports) {
        map_dll(&module.dll, dirs, wanted, seen, loaded)?;
    }
    Ok(())
}

fn map_dll(
    name: &str,
    dirs: (&Path, &Path),
    wanted: &dyn Fn(&str) -> bool,
    seen: &mut HashSet<String>,
    loaded: &mut Vec<(String, LoadedImage)>,
) -> Result<()> {
    let name = name.to_ascii_lowercase();
    let path = dirs.0.join(&name);
    if !seen.insert(name.clone()) || !wanted(&name) || !path.is_file() {
        return Ok(());
    }
    let original = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let prepared = prepare(&original).with_context(|| format!("preparing {}", path.display()))?;
    let image = load(&prepared, dirs.1).with_context(|| format!("loading {}", path.display()))?;
    map_imports(&image.info, dirs, wanted, seen, loaded)?;
    loaded.push((name, image));
    Ok(())
}

/// Resolves through `inner`, then through the exports of the title's DLLs.
pub struct WithTitleDlls<'a> {
    pub inner: &'a dyn ImportResolver,
    pub dlls: &'a [(String, LoadedImage)],
}

impl ImportResolver for WithTitleDlls<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if found != Resolution::Missing {
            return found;
        }
        self.dlls
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(dll))
            .and_then(|(_, image)| image.export_symbol(symbol))
            .map_or(Resolution::Missing, |address| Resolution::Found {
                address,
                provenance: Provenance::Title,
            })
    }
}

fn write_if_changed(path: &Path, bytes: &[u8]) -> Result<()> {
    crate::publish::write_if_changed(path, bytes)
        .with_context(|| format!("publishing {}", path.display()))
}

impl LoadedImage {
    pub fn base(&self) -> usize {
        self.module as usize
    }

    /// Parsed from the original image (imports, entry point, TLS callbacks).
    pub fn info(&self) -> &ImageInfo {
        &self.info
    }

    /// Address of an export of the image, if it has one by that name.
    pub fn export(&self, name: &str) -> Option<usize> {
        let name = CString::new(name).ok()?;
        // SAFETY: valid module handle and NUL-terminated name.
        unsafe { GetProcAddress(self.module, name.as_ptr().cast()) }
            .map(|f| f as *const () as usize)
    }

    /// Address of an export, by name or ordinal.
    pub fn export_symbol(&self, symbol: &ImportSymbol) -> Option<usize> {
        match symbol {
            ImportSymbol::Name { name, .. } => self.export(name),
            // SAFETY: MAKEINTRESOURCE-style ordinal lookup on a valid module.
            ImportSymbol::Ordinal(o) => unsafe { GetProcAddress(self.module, *o as usize as _) }
                .map(|f| f as *const () as usize),
        }
    }

    /// Fills every IAT slot of the image.
    ///
    /// Each import goes to `resolver`; whatever it cannot resolve gets an
    /// unimplemented-import stub that behaves according to `policy`.
    pub fn bind_imports(
        &self,
        resolver: &dyn ImportResolver,
        policy: UnimplementedPolicy,
    ) -> Result<BindReport> {
        let mut report = BindReport::default();
        let mut slots: Vec<(u32, usize)> = Vec::with_capacity(self.info.import_count());
        let mut unresolved: Vec<(u32, &str, &ImportSymbol)> = Vec::new();

        // Delay-load slots are bound eagerly too, so the title's own
        // delay-load helper (which would ask the host) never runs.
        for module in self.info.imports.iter().chain(&self.info.delay_imports) {
            for entry in &module.entries {
                match resolver.resolve(&module.dll, &entry.symbol) {
                    Resolution::Found {
                        address,
                        provenance,
                    } => {
                        match provenance {
                            Provenance::Hle => report.hle += 1,
                            Provenance::Host => report.host += 1,
                            Provenance::Title => report.title += 1,
                        }
                        slots.push((entry.iat_slot_rva, address));
                    }
                    Resolution::Missing => {
                        unresolved.push((entry.iat_slot_rva, &module.dll, &entry.symbol));
                    }
                }
            }
        }

        if !unresolved.is_empty() {
            let mut block = ThunkBlock::new(unresolved.len())?;
            for (slot, dll, symbol) in unresolved {
                let site: &'static ImportSite = Box::leak(Box::new(ImportSite {
                    dll: dll.to_owned(),
                    symbol: symbol.to_string(),
                    policy,
                    calls: AtomicU64::new(0),
                }));
                slots.push((slot, block.emit(site)?));
                report.missing.push(MissingImport {
                    dll: site.dll.clone(),
                    symbol: site.symbol.clone(),
                });
            }
            block.seal()?;
        }

        self.write_slots(&slots)?;
        tracing::info!(
            hle = report.hle,
            host = report.host,
            missing = report.missing.len(),
            "imports bound"
        );
        Ok(report)
    }

    /// Protects and restores each slot on its own: import tables can sit in
    /// sections with different protections (delay-load tables in `.didat`).
    fn write_slots(&self, slots: &[(u32, usize)]) -> Result<()> {
        for &(rva, address) in slots {
            let slot = (self.base() + rva as usize) as *mut u64;
            let mut old = 0;
            // SAFETY: the parser only yields slots inside the image.
            if unsafe { VirtualProtect(slot as *const c_void, 8, PAGE_READWRITE, &mut old) } == 0 {
                bail!(
                    "VirtualProtect(IAT slot {rva:#x}) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            // SAFETY: inside the image, now writable, 8-byte aligned by the PE format.
            unsafe { slot.write_volatile(address as u64) };
            let mut ignored = 0;
            // SAFETY: restoring the protection we just changed.
            unsafe { VirtualProtect(slot as *const c_void, 8, old, &mut ignored) };
        }
        Ok(())
    }

    /// Calls the image's TLS callbacks with `reason` (e.g. `DLL_PROCESS_ATTACH`).
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first.
    pub unsafe fn run_tls_callbacks(&self, reason: u32) {
        // SAFETY: forwarded from the caller.
        unsafe { self.tls_callbacks(reason, std::ptr::null_mut()) }
    }

    /// # Safety
    /// See [`Self::run_tls_callbacks`].
    unsafe fn tls_callbacks(&self, reason: u32, reserved: *mut c_void) {
        let Some(tls) = &self.info.tls else { return };
        for &rva in &tls.callback_rvas {
            type TlsCallback = unsafe extern "system" fn(*mut c_void, u32, *mut c_void);
            // SAFETY: the RVA came from the image's own TLS directory.
            let callback: TlsCallback = unsafe { std::mem::transmute(self.base() + rva as usize) };
            // SAFETY: the caller guarantees imports are bound.
            unsafe { callback(self.module, reason, reserved) };
        }
    }

    /// Initialises a DLL as the Windows loader would: its TLS callbacks,
    /// then `DllMain(DLL_PROCESS_ATTACH)`. From then on it hears of every
    /// thread start and end (see `threads`).
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first, and the DLLs this one
    /// depends on attached.
    pub unsafe fn attach(&self) -> Result<()> {
        // SAFETY: forwarded from the caller.
        if unsafe { self.notify(DLL_PROCESS_ATTACH, true, std::ptr::null_mut()) } == Some(0) {
            bail!("DllMain returned FALSE");
        }
        crate::threads::attached(self.base());
        Ok(())
    }

    /// `DLL_PROCESS_DETACH` as `FreeLibrary` sends it (TLS callbacks, then
    /// `DllMain`); the image hears of no more threads.
    ///
    /// # Safety
    /// Runs title code. The image must have been attached (or its attach
    /// failed), and no other thread may be using it.
    pub unsafe fn detach(&self) {
        crate::threads::detached(self.base());
        // SAFETY: forwarded from the caller.
        unsafe { self.notify(DLL_PROCESS_DETACH, true, std::ptr::null_mut()) };
    }

    /// Runs the image's TLS callbacks with `reason`, then, if `dll_main` and
    /// the image is a DLL with an entry point, its `DllMain`, whose result
    /// is returned. `reserved` is the entry points' third argument.
    ///
    /// # Safety
    /// Runs title code. Imports must be bound first.
    pub(crate) unsafe fn notify(
        &self,
        reason: u32,
        dll_main: bool,
        reserved: *mut c_void,
    ) -> Option<i32> {
        // SAFETY: forwarded from the caller.
        unsafe { self.tls_callbacks(reason, reserved) };
        if !dll_main || !self.info.is_dll() || self.info.entry_rva == 0 {
            return None;
        }
        type DllMain = unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> i32;
        // SAFETY: the entry RVA came from the original image header.
        let main: DllMain =
            unsafe { std::mem::transmute(self.base() + self.info.entry_rva as usize) };
        // SAFETY: forwarded from the caller.
        Some(unsafe { main(self.module, reason, reserved) })
    }

    /// Starts the title: on a new thread with the stack size from the image
    /// header, attaches `dlls` in order (see [`Self::attach`]), runs the
    /// image's TLS callbacks (`DLL_PROCESS_ATTACH`), then its original entry
    /// point. Returns the thread so the caller can join it.
    ///
    /// # Safety
    /// Runs title code. Imports of the image and of `dlls` must be bound.
    pub unsafe fn spawn_main(
        self: Arc<Self>,
        dlls: Vec<(String, LoadedImage)>,
    ) -> Result<std::thread::JoinHandle<Result<u32>>> {
        if self.info.entry_rva == 0 {
            bail!("image has no entry point");
        }
        pin_process_default_to_fast_cores();
        let stack = usize::try_from(self.info.stack_reserve)
            .unwrap_or(usize::MAX)
            .max(1 << 20);
        std::thread::Builder::new()
            .name("title-main".into())
            .stack_size(stack)
            .spawn(move || {
                for (name, dll) in &dlls {
                    // SAFETY: forwarded from the caller of `spawn_main`.
                    unsafe { dll.attach() }.with_context(|| format!("attaching {name}"))?;
                }
                // SAFETY: forwarded from the caller of `spawn_main`.
                unsafe { self.run_tls_callbacks(DLL_PROCESS_ATTACH) };
                crate::threads::attached(self.base());
                type Entry = unsafe extern "system" fn(*mut c_void) -> u32;
                // SAFETY: the entry RVA came from the original image header.
                let entry: Entry =
                    unsafe { std::mem::transmute(self.base() + self.info.entry_rva as usize) };
                // SAFETY: forwarded from the caller of `spawn_main`.
                Ok(unsafe { entry(std::ptr::null_mut()) })
            })
            .context("spawning title main thread")
    }

    /// Unmaps the image.
    ///
    /// # Safety
    /// No title code may be running or run later, and no pointer into the
    /// image may be used afterwards.
    pub unsafe fn unload(self) {
        crate::threads::unmapped(self.base());
        // SAFETY: guaranteed by the caller.
        unsafe { FreeLibrary(self.module) };
    }
}

/// Binary-compatible layout of Win32 `SYSTEM_CPU_SET_INFORMATION` (`CpuSet` variant),
/// queried dynamically from `kernel32.dll!GetSystemCpuSetInformation`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CpuSetInfo {
    size: u32,
    ty: i32,
    id: u32,
    group: u16,
    _logical_processor_index: u8,
    _core_index: u8,
    _last_level_cache_index: u8,
    _numa_node_index: u8,
    efficiency_class: u8,
    _all_flags: u8,
    _reserved: u32,
    _allocation_tag: u64,
}

const _: () = {
    assert!(size_of::<CpuSetInfo>() == 32);
    assert!(align_of::<CpuSetInfo>() == 8);
    assert!(std::mem::offset_of!(CpuSetInfo, id) == 8);
    assert!(std::mem::offset_of!(CpuSetInfo, group) == 12);
    assert!(std::mem::offset_of!(CpuSetInfo, efficiency_class) == 18);
};

/// Queries group 0 CPU sets `(id, efficiency_class)` from Windows.
fn cpu_sets() -> Vec<(u32, u8)> {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleA;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    type GetSystemCpuSetInformationFn =
        unsafe extern "system" fn(*mut CpuSetInfo, u32, *mut u32, HANDLE, u32) -> i32;

    // SAFETY: `kernel32.dll` is always loaded in every Win32 process.
    let k32 = unsafe { GetModuleHandleA(c"kernel32.dll".as_ptr().cast()) };
    if k32.is_null() {
        return Vec::new();
    }
    // SAFETY: valid module handle and NUL-terminated symbol name.
    let Some(proc) = (unsafe { GetProcAddress(k32, c"GetSystemCpuSetInformation".as_ptr().cast()) })
    else {
        return Vec::new();
    };
    // SAFETY: `kernel32!GetSystemCpuSetInformation` has this exact Win32 ABI signature.
    let get_cpu_sets = unsafe {
        std::mem::transmute::<unsafe extern "system" fn() -> isize, GetSystemCpuSetInformationFn>(
            proc,
        )
    };
    // SAFETY: returns a pseudo-handle to the current process.
    let process = unsafe { GetCurrentProcess() };
    let mut bytes = 0u32;
    // SAFETY: size query with null output buffer.
    unsafe { get_cpu_sets(std::ptr::null_mut(), 0, &mut bytes, process, 0) };
    if bytes == 0 {
        return Vec::new();
    }
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    let cap = (buffer.len() * 8).min(u32::MAX as usize) as u32;
    // SAFETY: `buffer` holds `cap` writable bytes aligned to 8 bytes.
    let ok = unsafe { get_cpu_sets(buffer.as_mut_ptr().cast(), cap, &mut bytes, process, 0) };
    if ok == 0 {
        return Vec::new();
    }
    let len = (bytes as usize).min(buffer.len() * 8);
    let mut sets = Vec::new();
    let mut at = 0usize;
    while at + size_of::<CpuSetInfo>() <= len {
        // SAFETY: `at + size_of::<CpuSetInfo>() <= len <= buffer.len() * 8`.
        let info = unsafe {
            buffer
                .as_ptr()
                .cast::<u8>()
                .add(at)
                .cast::<CpuSetInfo>()
                .read_unaligned()
        };
        if info.size == 0 {
            break;
        }
        // `Type == 0` is `CpuSetInformation`.
        if info.ty == 0 && info.group == 0 {
            sets.push((info.id, info.efficiency_class));
        }
        at = at.saturating_add(info.size as usize);
    }
    sets
}

/// Selects the highest `EfficiencyClass` CPU set IDs on hybrid CPUs; returns
/// empty on homogeneous processors (or empty input).
fn fast_cpu_sets(sets: &[(u32, u8)]) -> Vec<u32> {
    let Some(best) = sets.iter().map(|c| c.1).max() else {
        return Vec::new();
    };
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() {
        Vec::new()
    } else {
        fast
    }
}

fn fast_cores_enabled_from(value: Option<&str>) -> bool {
    value.and_then(|v| v.trim().parse::<u32>().ok()) != Some(0)
}

/// On hybrid CPUs (when `PORTSIDE_FAST_CORES != 0`), steers the process's
/// default CPU sets to the highest `EfficiencyClass` (P-cores) before
/// launching `title-main`. Title threads inherit this soft preference by
/// default, while threads that explicitly call `SetThreadSelectedCpuSets`
/// (e.g. E-core-pinned background workers) cleanly override it.
fn pin_process_default_to_fast_cores() {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessDefaultCpuSets};

    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let env = std::env::var("PORTSIDE_FAST_CORES").ok();
        if !fast_cores_enabled_from(env.as_deref()) {
            return;
        }
        let sets = cpu_sets();
        let fast = fast_cpu_sets(&sets);
        if fast.is_empty() {
            return;
        }
        // SAFETY: current process pseudo-handle and OS-returned CPU set IDs.
        let ok = unsafe {
            SetProcessDefaultCpuSets(GetCurrentProcess(), fast.as_ptr(), fast.len() as u32)
        };
        if ok == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "could not steer process default CPU sets to fast cores"
            );
        } else {
            tracing::info!(
                fast = fast.len(),
                of = sets.len(),
                "process default CPU sets steered to fast cores (PORTSIDE_FAST_CORES=0: not)"
            );
        }
    });
}

#[cfg(test)]
mod cpu_set_tests {
    use super::*;

    #[test]
    fn fast_cpu_sets_selects_p_cores_only_on_hybrid_topologies() {
        // Simulated i9-13900K: 16 P-core HT threads (class 1) + 16 E-cores (class 0).
        let mut hybrid = Vec::new();
        for id in 256..272 {
            hybrid.push((id, 1u8));
        }
        for id in 272..288 {
            hybrid.push((id, 0u8));
        }
        let expected: Vec<u32> = (256..272).collect();
        assert_eq!(fast_cpu_sets(&hybrid), expected);

        // Homogeneous topologies return empty (no process default override).
        assert!(fast_cpu_sets(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_cpu_sets(&[(256, 1), (257, 1)]).is_empty());
        assert!(fast_cpu_sets(&[]).is_empty());
    }

    #[test]
    fn fast_cores_env_disables_only_on_zero() {
        assert!(fast_cores_enabled_from(None));
        assert!(fast_cores_enabled_from(Some("1")));
        assert!(fast_cores_enabled_from(Some("2")));
        assert!(fast_cores_enabled_from(Some("3")));
        assert!(fast_cores_enabled_from(Some("invalid")));
        assert!(!fast_cores_enabled_from(Some("0")));
        assert!(!fast_cores_enabled_from(Some(" 0 ")));
    }

    #[test]
    fn host_cpu_sets_are_queried_cleanly() {
        assert!(!cpu_sets().is_empty());
    }
}
