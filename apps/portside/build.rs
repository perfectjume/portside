//! portside-runtime.exe exports `D3D12SDKVersion` and `D3D12SDKPath` (main.rs): Windows'
//! Direct3D 12 reads them from the process's executable to load Microsoft's
//! newer runtime from `D3D12\` beside it. An executable exports nothing by
//! itself, so the linker is told to.
//!
//! Direct3D 12 reads `D3D12SDKVersion` when `d3d12.dll` is loaded. Imported the
//! usual way, it is loaded before `main` runs, so the version `main` sets from
//! the `D3D12` folder (or Windows' own, without one) came too late and every
//! start asked for 614. Loaded on its first use instead, it reads that version.
//!
//! It also gets a version resource: its FileDescription is the name Task Manager, the volume
//! mixer and "Open with" show for the process (the window title's names, `brand.rs`), where
//! Windows otherwise shows the file name.

/// FileDescription and ProductName (see `crates/portside-gpu/src/brand.rs`).
const SHOWN_DESCRIPTION: &str = "Grand Theft Auto VI (Portside)";
const SHOWN_PRODUCT: &str = "Portside";
/// Who made Portside (CompanyName, the publisher Task Manager shows) and its copyright line;
/// the upstream authors keep theirs (README, Credits and License).
const SHOWN_AUTHOR: &str = "Renjume";
const SHOWN_COPYRIGHT: &str = "Portside changes © 2026 Renjume. GPL-3.0-or-later; upstream authors: README Credits.";
const RT_VERSION: u16 = 16;
const LANG_EN_US: u16 = 0x0409;

fn main() {
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        if let Some(out_dir) = std::env::var_os("OUT_DIR") {
            let res = std::path::PathBuf::from(out_dir).join("portside-version.res");
            std::fs::write(&res, version_resource()).expect("writing the version resource");
            println!("cargo:rustc-link-arg-bins={}", res.display());
        }
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
        // `PORTSIDE_SEGMENT_HEAP=1` at build time: the process's heaps are Windows' segment heap
        // (`segment-heap.manifest`), an experiment against heap contention on many threads.
        println!("cargo:rerun-if-env-changed=PORTSIDE_SEGMENT_HEAP");
        println!("cargo:rerun-if-changed=segment-heap.manifest");
        if std::env::var("PORTSIDE_SEGMENT_HEAP").as_deref() == Ok("1") {
            let manifest = std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("segment-heap.manifest");
            println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
            println!("cargo:rustc-link-arg-bins=/MANIFESTINPUT:{}", manifest.display());
        }
    }
}

/// A .res file holding one VS_VERSIONINFO (English, Unicode): the fixed part with the package
/// version, then FileDescription, FileVersion, ProductName and ProductVersion. No copyright or
/// company lines.
fn version_resource() -> Vec<u8> {
    let mut v = [0u16; 4];
    for (slot, part) in v.iter_mut().zip(std::env::var("CARGO_PKG_VERSION").unwrap_or_default().split('.')) {
        *slot = part.parse().unwrap_or(0);
    }
    let dotted = format!("{}.{}.{}.{}", v[0], v[1], v[2], v[3]);
    let ms = (u32::from(v[0]) << 16) | u32::from(v[1]);
    let ls = (u32::from(v[2]) << 16) | u32::from(v[3]);
    let mut fixed = Vec::with_capacity(52);
    for dword in [
        0xFEEF_04BD, // signature
        0x0001_0000, // structure version
        ms,
        ls,
        ms,
        ls,
        0x3F,        // flags mask
        0,           // flags
        0x0004_0004, // VOS_NT_WINDOWS32
        1,           // VFT_APP
        0,
        0,
        0,
    ] {
        fixed.extend_from_slice(&u32::to_le_bytes(dword));
    }
    let text = |key: &str, value: &str| version_node(key, 1, &utf16z(value), value.encode_utf16().count() as u16 + 1, &[]);
    let strings = [
        text("CompanyName", SHOWN_AUTHOR),
        text("FileDescription", SHOWN_DESCRIPTION),
        text("FileVersion", &dotted),
        text("LegalCopyright", SHOWN_COPYRIGHT),
        text("ProductName", SHOWN_PRODUCT),
        text("ProductVersion", &dotted),
    ];
    let table = version_node("040904B0", 1, &[], 0, &strings);
    let string_info = version_node("StringFileInfo", 1, &[], 0, &[table]);
    let mut translation = Vec::new();
    translation.extend_from_slice(&LANG_EN_US.to_le_bytes());
    translation.extend_from_slice(&0x04B0u16.to_le_bytes()); // Unicode
    let var = version_node("Translation", 0, &translation, translation.len() as u16, &[]);
    let var_info = version_node("VarFileInfo", 1, &[], 0, &[var]);
    let info = version_node("VS_VERSION_INFO", 0, &fixed, fixed.len() as u16, &[string_info, var_info]);

    // The .res file: the empty entry every one starts with, then RT_VERSION 1.
    let mut res = Vec::new();
    for (kind, name, flags, lang, data) in [(0, 0, 0, 0, &[][..]), (RT_VERSION, 1, 0x0030, LANG_EN_US, &info[..])] {
        res.extend_from_slice(&(data.len() as u32).to_le_bytes());
        res.extend_from_slice(&32u32.to_le_bytes()); // header size
        res.extend_from_slice(&0xFFFFu16.to_le_bytes());
        res.extend_from_slice(&u16::to_le_bytes(kind));
        res.extend_from_slice(&0xFFFFu16.to_le_bytes());
        res.extend_from_slice(&u16::to_le_bytes(name));
        res.extend_from_slice(&0u32.to_le_bytes()); // data version
        res.extend_from_slice(&u16::to_le_bytes(flags));
        res.extend_from_slice(&u16::to_le_bytes(lang));
        res.extend_from_slice(&0u32.to_le_bytes()); // version
        res.extend_from_slice(&0u32.to_le_bytes()); // characteristics
        res.extend_from_slice(data);
        pad4(&mut res);
    }
    res
}

/// One node of a version block: length, value length, type, key, value, children, each part
/// starting on a 4-byte boundary. `value_len` counts bytes for binary values, characters for text.
fn version_node(key: &str, kind: u16, value: &[u8], value_len: u16, children: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![0, 0];
    out.extend_from_slice(&value_len.to_le_bytes());
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(&utf16z(key));
    pad4(&mut out);
    out.extend_from_slice(value);
    for child in children {
        pad4(&mut out);
        out.extend_from_slice(child);
    }
    let len = out.len() as u16;
    out[..2].copy_from_slice(&len.to_le_bytes());
    out
}

fn utf16z(s: &str) -> Vec<u8> {
    s.encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect()
}

fn pad4(v: &mut Vec<u8>) {
    while !v.len().is_multiple_of(4) {
        v.push(0);
    }
}
