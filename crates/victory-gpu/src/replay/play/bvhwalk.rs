//! `--bvh <address>[@<root>]`: a ray-tracing structure in a capture's title
//! memory, read on the CPU from `contents.bin` (no card work). Without
//! `@<root>` the first 256 bytes at the address are shown as dwords and
//! floats (to find the header's root); with it the tree is walked from the
//! node `<root>` names (a node pointer: kind in its low three bits, the node
//! `(pointer >> 3) << 6` bytes past the address), and what it holds is said:
//! nodes by kind, depth, pointers into memory the capture lacks, nodes met
//! twice, and the largest boxes.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result};
use victory_shader::bvh;

use super::{find, read_at};
use crate::replay::wire::{Frame, ZERO};

/// A piece of title memory the capture holds: its title address, length,
/// where its bytes are in `contents.bin` (or [`ZERO`]), and whether it is a
/// copy of a title buffer rather than a mapped window of title memory.
struct Piece {
    at: u64,
    len: u64,
    file: u64,
    buffer: bool,
    /// In `deltas.bin` (bytes a submission found changed), not `contents.bin`.
    delta: bool,
}

/// The title address and size a host copy's name gives ("title memory
/// 0xdb6c00000+0x400000 ...", "title buffer 0x35c20000+0xae00000 ...").
fn named_range(name: &str) -> Option<(u64, u64, bool)> {
    let (rest, buffer) = if let Some(r) = name.strip_prefix("title memory 0x") {
        (r, false)
    } else if let Some(r) = name.strip_prefix("title buffer 0x") {
        (r, true)
    } else {
        return None;
    };
    let (addr, rest) = rest.split_once("+0x")?;
    let size: String = rest.chars().take_while(char::is_ascii_hexdigit).collect();
    Some((u64::from_str_radix(addr, 16).ok()?, u64::from_str_radix(&size, 16).ok()?, buffer))
}

struct Memory {
    pieces: Vec<Piece>,
    file: File,
    deltas: File,
}

impl Memory {
    fn open(folder: &Path, frame: &Frame) -> Result<Memory> {
        let by_id: HashMap<u32, &crate::replay::wire::Resource> = frame.resources.iter().map(|r| (r.id, r)).collect();
        let mut pieces = Vec::new();
        for c in &frame.contents {
            let Some(r) = by_id.get(&c.res) else { continue };
            if r.idle {
                continue;
            }
            let Some((at, size, buffer)) = named_range(&r.name) else { continue };
            if c.first >= size {
                continue;
            }
            pieces.push(Piece { at: at + c.first, len: c.len.min(size - c.first), file: c.file, buffer, delta: false });
        }
        // Mapped windows first: shaders reach title memory by address through them.
        pieces.sort_by_key(|p| (p.buffer, p.at));
        // Memory the CPU sees is in the submissions' changes instead: the
        // latest first, ahead of the frame's start.
        let mut changes = Vec::new();
        for submit in frame.submits.iter().rev() {
            for d in &submit.deltas {
                let Some(r) = by_id.get(&d.res) else { continue };
                let Some((at, size, buffer)) = named_range(&r.name) else { continue };
                if d.at >= size {
                    continue;
                }
                changes.push(Piece { at: at + d.at, len: d.len.min(size - d.at), file: d.file, buffer, delta: true });
            }
        }
        changes.extend(pieces);
        Ok(Memory {
            pieces: changes,
            file: File::open(folder.join("contents.bin"))?,
            deltas: File::open(folder.join("deltas.bin"))?,
        })
    }

    /// `len` bytes at title address `at`, if one piece holds all of them.
    fn read(&self, at: u64, len: usize) -> Option<Vec<u8>> {
        let p = self.pieces.iter().find(|p| p.at <= at && at + len as u64 <= p.at + p.len)?;
        let mut bytes = vec![0u8; len];
        if p.file != ZERO {
            read_at(if p.delta { &self.deltas } else { &self.file }, &mut bytes, p.file + (at - p.at)).ok()?;
        }
        Some(bytes)
    }

    fn words<const N: usize>(&self, at: u64) -> Option<[u32; N]> {
        let bytes = self.read(at, 4 * N)?;
        Some(std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap_or_default())))
    }
}

fn hex(text: &str) -> Option<u64> {
    u64::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok()
}

/// See the module's description.
pub fn bvh(folder: &Path, text: &str) -> Result<Vec<String>> {
    let folder = find(folder)?;
    let frame = Frame::read(&folder.join("frame.bin"))?;
    let memory = Memory::open(&folder, &frame)?;
    let (base, root) = match text.split_once('@') {
        Some((a, r)) => (hex(a).context("--bvh: the address")?, Some(hex(r).context("--bvh: the root pointer")?)),
        None => (hex(text).context("--bvh: the address")?, None),
    };
    let mut out = vec![format!(
        "{} pieces of title memory in the capture ({} of them changes found at submissions: {} of windows, {} of buffers; {} start contents of windows)",
        memory.pieces.len(),
        memory.pieces.iter().filter(|p| p.delta).count(),
        memory.pieces.iter().filter(|p| p.delta && !p.buffer).count(),
        memory.pieces.iter().filter(|p| p.delta && p.buffer).count(),
        memory.pieces.iter().filter(|p| !p.delta && !p.buffer).count()
    )];
    let windows = frame.resources.iter().filter(|r| r.name.starts_with("title memory 0x")).count();
    let upload = frame
        .resources
        .iter()
        .filter(|r| r.name.starts_with("title memory 0x") && matches!(&r.place, crate::replay::wire::Place::Committed { props, .. } if props.kind == 5))
        .count();
    out.push(format!("windows of title memory: {windows}, {upload} of them in card memory the CPU sees (heap kind 5)"));
    let Some(root) = root else {
        for r in &frame.resources {
            if let Some((at, size, _)) = named_range(&r.name)
                && at <= base
                && base < at + size
            {
                let has = frame.contents.iter().filter(|c| c.res == r.id).count();
                let mut changes: Vec<(u64, u64)> = frame
                    .submits
                    .iter()
                    .flat_map(|s| s.deltas.iter())
                    .filter(|d| d.res == r.id)
                    .map(|d| (at + d.at, d.len))
                    .collect();
                changes.sort_unstable();
                changes.dedup();
                let near: Vec<String> = changes
                    .iter()
                    .filter(|(a, l)| a + l + 0x10000 > base && *a < base + 0x10000)
                    .take(12)
                    .map(|(a, l)| format!("{a:#x}+{l:#x}"))
                    .collect();
                out.push(format!(
                    "  its changes found at submissions: {} ({} bytes), within 64 KiB of the address: {}",
                    changes.len(),
                    changes.iter().map(|c| c.1).sum::<u64>(),
                    near.join(" ")
                ));
                out.push(format!("covered by #{} '{}' idle {} late {} place {:?} with {has} contents records", r.id, r.name, r.idle, r.late, r.place));
            }
        }
        for row in 0..16u64 {
            let at = base + 16 * row;
            match memory.words::<4>(at) {
                Some(w) => out.push(format!(
                    "{at:#x}: {:08x} {:08x} {:08x} {:08x}   {:?}",
                    w[0],
                    w[1],
                    w[2],
                    w[3],
                    w.map(f32::from_bits)
                )),
                None => out.push(format!("{at:#x}: not in the capture")),
            }
        }
        return Ok(out);
    };
    walk(&memory, base, root, &mut out);
    Ok(out)
}

/// How big a box is: its largest side (infinite for a box with NaN or
/// infinite bounds, negative for an empty one).
fn side(b: &[f32; 6]) -> f32 {
    if b.iter().any(|v| !v.is_finite()) {
        return f32::INFINITY;
    }
    (b[3] - b[0]).max(b[4] - b[1]).max(b[5] - b[2])
}

fn walk(memory: &Memory, base: u64, root: u64, out: &mut Vec<String>) {
    const MOST: usize = 8_000_000;
    let mut stack = vec![(root, 0u32, [0f32; 6])];
    let mut seen: HashSet<u64> = HashSet::new();
    let mut kinds = [0u64; 8];
    let mut twice = 0u64;
    let mut missing = 0u64;
    let mut deepest = 0u32;
    let mut by_depth: Vec<u64> = Vec::new();
    // (side, depth, child kind, the box)
    let mut biggest: Vec<(f32, u32, u32, [f32; 6])> = Vec::new();
    let mut bad_boxes = 0u64;
    let mut instance_sides: Vec<f32> = Vec::new();
    let mut first_missing = Vec::new();
    while let Some((pointer, depth, parent_box)) = stack.pop() {
        if seen.len() >= MOST {
            out.push(format!("stopped after {MOST} nodes"));
            break;
        }
        let kind = bvh::kind(pointer);
        let at = base.wrapping_add((pointer >> 3) << 6);
        if !seen.insert(at | u64::from(kind)) {
            twice += 1;
            continue;
        }
        kinds[kind as usize] += 1;
        deepest = deepest.max(depth);
        if by_depth.len() <= depth as usize {
            by_depth.resize(depth as usize + 1, 0);
        }
        by_depth[depth as usize] += 1;
        if kind == 6 {
            instance_sides.push(side(&parent_box));
        }
        if kind != 4 && kind != 5 {
            continue;
        }
        let Some(words) = memory.words::<28>(at) else {
            missing += 1;
            if first_missing.len() < 5 {
                first_missing.push(format!("{at:#x} (pointer {pointer:#x}, depth {depth})"));
            }
            continue;
        };
        let children = bvh::children(&words);
        let boxes = if kind == 5 { bvh::boxes32(&words) } else { bvh::boxes16(&words) };
        for (c, b) in children.iter().zip(boxes.iter()) {
            if *c == u32::MAX {
                continue;
            }
            let s = side(b);
            if !s.is_finite() {
                bad_boxes += 1;
            }
            biggest.push((s, depth + 1, bvh::kind(u64::from(*c)), *b));
            if biggest.len() > 4096 {
                biggest.sort_by(|a, b| b.0.total_cmp(&a.0));
                biggest.truncate(64);
            }
            stack.push((u64::from(*c), depth + 1, *b));
        }
    }
    biggest.sort_by(|a, b| b.0.total_cmp(&a.0));
    out.push(format!(
        "from {base:#x} pointer {root:#x}: {} nodes; by kind {:?} (0-3 triangles, 4/5 boxes, 6 instances, 7 procedural); deepest {deepest}; met twice {twice}; not in the capture {missing}; boxes with NaN or infinite bounds {bad_boxes}",
        seen.len(),
        kinds
    ));
    out.push(format!("nodes by depth: {by_depth:?}"));
    if !first_missing.is_empty() {
        out.push(format!("first nodes not in the capture: {}", first_missing.join(", ")));
    }
    if !instance_sides.is_empty() {
        instance_sides.sort_by(|a, b| b.total_cmp(a));
        let n = instance_sides.len();
        out.push(format!(
            "instance boxes, largest side: the biggest {:?}; median {:.1}; over 1,000: {}; over 100,000: {}",
            &instance_sides[..n.min(10)],
            instance_sides[n / 2],
            instance_sides.iter().filter(|s| **s > 1000.0).count(),
            instance_sides.iter().filter(|s| **s > 100_000.0).count()
        ));
    }
    for (s, depth, kind, b) in biggest.iter().take(15) {
        out.push(format!("  box side {s:.1} at depth {depth}, child kind {kind}: {b:?}"));
    }
}
