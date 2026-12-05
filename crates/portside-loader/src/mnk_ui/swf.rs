//! Pure-Rust SWF / Scaleform GFx (`FWS` / `CWS` / `GFX` / `CFX`) parser,
//! Stage 0 diagnostic inspector, and in-memory icon rewriter.
//!
//! Replaces `Main_Button_<N>` symbols (whether defined directly as
//! `DefineShape/2/3/4` or wrapped in a `DefineSprite`) with newly allocated
//! `DefineBitsLossless2` (32-bit premultiplied ARGB) + `DefineShape3`
//! (clipped smoothed bitmap fill `0x41`) tags so parent `InputIconV2` hold
//! rings, press animations, `ColorTransform` dimming, and inline text metrics
//! keep working natively inside Scaleform GFx.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use portside_core::mnk_bindings::{KeyGlyph, MnkBindings, PadAction};

use super::render::{self, RgbaImage};

/// Maximum uncompressed SWF/GFx size we will allocate (64 MiB safety cap).
const MAX_SWF_UNCOMPRESSED: usize = 64 * 1024 * 1024;

// Standard SWF tag codes relevant to icon inspection & rewriting.
pub const TAG_END: u16 = 0;
pub const TAG_SHOW_FRAME: u16 = 1;
pub const TAG_DEFINE_SHAPE: u16 = 2;
pub const TAG_PLACE_OBJECT: u16 = 4;
pub const TAG_REMOVE_OBJECT: u16 = 5;
pub const TAG_DEFINE_BITS: u16 = 6;
pub const TAG_DEFINE_BITS_LOSSLESS: u16 = 20;
pub const TAG_DEFINE_BITS_JPEG2: u16 = 21;
pub const TAG_DEFINE_SHAPE2: u16 = 22;
pub const TAG_PLACE_OBJECT2: u16 = 26;
pub const TAG_REMOVE_OBJECT2: u16 = 28;
pub const TAG_DEFINE_SHAPE3: u16 = 32;
pub const TAG_DEFINE_BITS_JPEG3: u16 = 35;
pub const TAG_DEFINE_BITS_LOSSLESS2: u16 = 36;
pub const TAG_DEFINE_SPRITE: u16 = 39;
pub const TAG_EXPORT_ASSETS: u16 = 56;
pub const TAG_PLACE_OBJECT3: u16 = 70;
pub const TAG_SYMBOL_CLASS: u16 = 76;
pub const TAG_DEFINE_SHAPE4: u16 = 83;
// Scaleform GFx custom extension tags.
pub const TAG_GFX_EXPORTER_INFO: u16 = 1000;
pub const TAG_GFX_DEFINE_EXTERNAL_IMAGE: u16 = 1001;
pub const TAG_GFX_DEFINE_SUB_IMAGE: u16 = 1008;
pub const TAG_GFX_DEFINE_EXTERNAL_IMAGE2: u16 = 1009;

/// Supported SWF / Scaleform GFx container magic headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwfMagic {
    Fws,
    Cws,
    Gfx,
    Cfx,
}

impl SwfMagic {
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        match b {
            b"FWS" => Some(Self::Fws),
            b"CWS" => Some(Self::Cws),
            b"GFX" => Some(Self::Gfx),
            b"CFX" => Some(Self::Cfx),
            _ => None,
        }
    }

    pub const fn as_bytes(self) -> [u8; 3] {
        match self {
            Self::Fws => *b"FWS",
            Self::Cws => *b"CWS",
            Self::Gfx => *b"GFX",
            Self::Cfx => *b"CFX",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fws => "FWS",
            Self::Cws => "CWS",
            Self::Gfx => "GFX",
            Self::Cfx => "CFX",
        }
    }

    pub const fn is_compressed(self) -> bool {
        matches!(self, Self::Cws | Self::Cfx)
    }
}

/// SWF `RECT` in TWIPS (`1 pixel = 20 twips`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SwfRect {
    pub xmin: i32,
    pub xmax: i32,
    pub ymin: i32,
    pub ymax: i32,
}

impl SwfRect {
    pub const fn width(self) -> i32 {
        self.xmax.saturating_sub(self.xmin)
    }

    pub const fn height(self) -> i32 {
        self.ymax.saturating_sub(self.ymin)
    }

    pub const fn is_valid(self) -> bool {
        self.xmax > self.xmin && self.ymax > self.ymin
    }

    pub fn union(self, other: Self) -> Self {
        if !self.is_valid() {
            return other;
        }
        if !other.is_valid() {
            return self;
        }
        Self {
            xmin: self.xmin.min(other.xmin),
            xmax: self.xmax.max(other.xmax),
            ymin: self.ymin.min(other.ymin),
            ymax: self.ymax.max(other.ymax),
        }
    }
}

/// SWF 2D affine `MATRIX` (scale/skew in 16.16 fixed-point, translate in TWIPS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwfMatrix {
    pub scale_x: i32,
    pub scale_y: i32,
    pub rotate_skew0: i32,
    pub rotate_skew1: i32,
    pub translate_x: i32,
    pub translate_y: i32,
}

impl Default for SwfMatrix {
    fn default() -> Self {
        Self::identity()
    }
}

impl SwfMatrix {
    pub const fn identity() -> Self {
        Self {
            scale_x: 1 << 16,
            scale_y: 1 << 16,
            rotate_skew0: 0,
            rotate_skew1: 0,
            translate_x: 0,
            translate_y: 0,
        }
    }

    /// Transforms a TWIPS point `(x, y)` through this affine matrix.
    pub fn transform_point(self, x: i32, y: i32) -> (i32, i32) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        let sx = f64::from(self.scale_x) / 65536.0;
        let sy = f64::from(self.scale_y) / 65536.0;
        let r0 = f64::from(self.rotate_skew0) / 65536.0;
        let r1 = f64::from(self.rotate_skew1) / 65536.0;
        let nx = sx * xf + r1 * yf + f64::from(self.translate_x);
        let ny = r0 * xf + sy * yf + f64::from(self.translate_y);
        (nx.round() as i32, ny.round() as i32)
    }

    /// Transforms an axis-aligned `SwfRect` by transforming all four corners.
    pub fn transform_rect(self, r: SwfRect) -> SwfRect {
        if !r.is_valid() {
            return r;
        }
        let corners = [
            self.transform_point(r.xmin, r.ymin),
            self.transform_point(r.xmax, r.ymin),
            self.transform_point(r.xmin, r.ymax),
            self.transform_point(r.xmax, r.ymax),
        ];
        let mut out = SwfRect {
            xmin: corners[0].0,
            xmax: corners[0].0,
            ymin: corners[0].1,
            ymax: corners[0].1,
        };
        for &(x, y) in &corners[1..] {
            out.xmin = out.xmin.min(x);
            out.xmax = out.xmax.max(x);
            out.ymin = out.ymin.min(y);
            out.ymax = out.ymax.max(y);
        }
        out
    }

    /// Composes `self` after `inner` (i.e. applies `inner`, then `self`).
    pub fn concat(self, inner: Self) -> Self {
        let a1 = f64::from(self.scale_x) / 65536.0;
        let b1 = f64::from(self.rotate_skew0) / 65536.0;
        let c1 = f64::from(self.rotate_skew1) / 65536.0;
        let d1 = f64::from(self.scale_y) / 65536.0;
        let tx1 = f64::from(self.translate_x);
        let ty1 = f64::from(self.translate_y);

        let a2 = f64::from(inner.scale_x) / 65536.0;
        let b2 = f64::from(inner.rotate_skew0) / 65536.0;
        let c2 = f64::from(inner.rotate_skew1) / 65536.0;
        let d2 = f64::from(inner.scale_y) / 65536.0;
        let tx2 = f64::from(inner.translate_x);
        let ty2 = f64::from(inner.translate_y);

        Self {
            scale_x: ((a1 * a2 + c1 * b2) * 65536.0).round() as i32,
            rotate_skew0: ((b1 * a2 + d1 * b2) * 65536.0).round() as i32,
            rotate_skew1: ((a1 * c2 + c1 * d2) * 65536.0).round() as i32,
            scale_y: ((b1 * c2 + d1 * d2) * 65536.0).round() as i32,
            translate_x: (a1 * tx2 + c1 * ty2 + tx1).round() as i32,
            translate_y: (b1 * tx2 + d1 * ty2 + ty1).round() as i32,
        }
    }
}

/// MSB-first SWF bitstream reader with full bounds checking.
pub struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    pub fn byte_offset(&self) -> usize {
        self.byte_pos + usize::from(self.bit_pos > 0)
    }

    pub fn remaining_bytes(&self) -> usize {
        self.data.len().saturating_sub(self.byte_offset())
    }

    pub fn align_byte(&mut self) {
        if self.bit_pos != 0 {
            self.byte_pos = self.byte_pos.saturating_add(1);
            self.bit_pos = 0;
        }
    }

    pub fn read_bit(&mut self) -> Option<bool> {
        self.read_ub(1).map(|v| v != 0)
    }

    pub fn read_ub(&mut self, mut bits: u8) -> Option<u32> {
        if bits == 0 {
            return Some(0);
        }
        if bits > 32 {
            return None;
        }
        let mut out = 0u32;
        while bits > 0 {
            let byte = *self.data.get(self.byte_pos)?;
            let avail = 8 - self.bit_pos;
            let take = bits.min(avail);
            let shift = avail - take;
            let mask = if take == 8 { 0xFF } else { (1u8 << take) - 1 };
            let chunk = (byte >> shift) & mask;
            out = (out << take) | u32::from(chunk);
            self.bit_pos += take;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
            bits -= take;
        }
        Some(out)
    }

    pub fn read_sb(&mut self, bits: u8) -> Option<i32> {
        if bits == 0 {
            return Some(0);
        }
        let raw = self.read_ub(bits)?;
        if bits == 32 {
            return Some(raw as i32);
        }
        let shift = 32 - bits;
        Some(((raw << shift) as i32) >> shift)
    }

    pub fn read_u8(&mut self) -> Option<u8> {
        self.align_byte();
        let b = *self.data.get(self.byte_pos)?;
        self.byte_pos += 1;
        Some(b)
    }

    pub fn read_u16(&mut self) -> Option<u16> {
        self.align_byte();
        let slice = self.data.get(self.byte_pos..self.byte_pos + 2)?;
        self.byte_pos += 2;
        Some(u16::from_le_bytes([slice[0], slice[1]]))
    }

    pub fn read_i16(&mut self) -> Option<i16> {
        self.read_u16().map(|v| v as i16)
    }

    pub fn read_u32(&mut self) -> Option<u32> {
        self.align_byte();
        let slice = self.data.get(self.byte_pos..self.byte_pos + 4)?;
        self.byte_pos += 4;
        Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    pub fn read_cstr(&mut self) -> Option<String> {
        self.align_byte();
        let tail = self.data.get(self.byte_pos..)?;
        let nul = tail.iter().position(|&b| b == 0)?;
        let s = String::from_utf8_lossy(&tail[..nul]).into_owned();
        self.byte_pos += nul + 1;
        Some(s)
    }

    pub fn read_pascal_str(&mut self) -> Option<String> {
        let len = usize::from(self.read_u8()?);
        let slice = self.data.get(self.byte_pos..self.byte_pos + len)?;
        self.byte_pos += len;
        let trimmed = slice.split(|&b| b == 0).next().unwrap_or(slice);
        Some(String::from_utf8_lossy(trimmed).into_owned())
    }

    pub fn read_rect(&mut self) -> Option<SwfRect> {
        self.align_byte();
        let nbits = self.read_ub(5)? as u8;
        let xmin = self.read_sb(nbits)?;
        let xmax = self.read_sb(nbits)?;
        let ymin = self.read_sb(nbits)?;
        let ymax = self.read_sb(nbits)?;
        self.align_byte();
        Some(SwfRect {
            xmin,
            xmax,
            ymin,
            ymax,
        })
    }

    pub fn read_matrix(&mut self) -> Option<SwfMatrix> {
        self.align_byte();
        let mut m = SwfMatrix::identity();
        if self.read_bit()? {
            let nbits = self.read_ub(5)? as u8;
            m.scale_x = self.read_sb(nbits)?;
            m.scale_y = self.read_sb(nbits)?;
        }
        if self.read_bit()? {
            let nbits = self.read_ub(5)? as u8;
            m.rotate_skew0 = self.read_sb(nbits)?;
            m.rotate_skew1 = self.read_sb(nbits)?;
        }
        let ntrans = self.read_ub(5)? as u8;
        if ntrans > 0 {
            m.translate_x = self.read_sb(ntrans)?;
            m.translate_y = self.read_sb(ntrans)?;
        }
        self.align_byte();
        Some(m)
    }
}

/// MSB-first SWF bitstream writer.
#[derive(Default)]
pub struct BitWriter {
    buf: Vec<u8>,
    cur: u8,
    bits_used: u8,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn write_bit(&mut self, bit: bool) {
        self.write_ub(u32::from(bit), 1);
    }

    pub fn write_ub(&mut self, val: u32, mut bits: u8) {
        while bits > 0 {
            let space = 8 - self.bits_used;
            let take = bits.min(space);
            let shift_src = bits - take;
            let mask = if take == 8 { 0xFF } else { (1u32 << take) - 1 };
            let chunk = ((val >> shift_src) & mask) as u8;
            self.cur |= chunk << (space - take);
            self.bits_used += take;
            if self.bits_used == 8 {
                self.buf.push(self.cur);
                self.cur = 0;
                self.bits_used = 0;
            }
            bits -= take;
        }
    }

    pub fn write_sb(&mut self, val: i32, bits: u8) {
        if bits == 0 {
            return;
        }
        let mask = if bits >= 32 {
            u32::MAX
        } else {
            (1u32 << bits) - 1
        };
        self.write_ub((val as u32) & mask, bits);
    }

    pub fn align_byte(&mut self) {
        if self.bits_used != 0 {
            self.buf.push(self.cur);
            self.cur = 0;
            self.bits_used = 0;
        }
    }

    pub fn write_u8(&mut self, v: u8) {
        self.align_byte();
        self.buf.push(v);
    }

    pub fn write_u16(&mut self, v: u16) {
        self.align_byte();
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_u32(&mut self, v: u32) {
        self.align_byte();
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.align_byte();
        self.buf.extend_from_slice(bytes);
    }

    pub fn write_rect(&mut self, r: SwfRect) {
        self.align_byte();
        let nbits = min_signed_bits(&[r.xmin, r.xmax, r.ymin, r.ymax]).min(31);
        self.write_ub(u32::from(nbits), 5);
        self.write_sb(r.xmin, nbits);
        self.write_sb(r.xmax, nbits);
        self.write_sb(r.ymin, nbits);
        self.write_sb(r.ymax, nbits);
        self.align_byte();
    }

    pub fn write_matrix(&mut self, m: SwfMatrix) {
        self.align_byte();
        let has_scale = m.scale_x != (1 << 16) || m.scale_y != (1 << 16);
        self.write_bit(has_scale);
        if has_scale {
            let nbits = min_signed_bits(&[m.scale_x, m.scale_y]).clamp(1, 31);
            self.write_ub(u32::from(nbits), 5);
            self.write_sb(m.scale_x, nbits);
            self.write_sb(m.scale_y, nbits);
        }
        let has_rotate = m.rotate_skew0 != 0 || m.rotate_skew1 != 0;
        self.write_bit(has_rotate);
        if has_rotate {
            let nbits = min_signed_bits(&[m.rotate_skew0, m.rotate_skew1]).clamp(1, 31);
            self.write_ub(u32::from(nbits), 5);
            self.write_sb(m.rotate_skew0, nbits);
            self.write_sb(m.rotate_skew1, nbits);
        }
        let ntrans = min_signed_bits(&[m.translate_x, m.translate_y]).min(31);
        self.write_ub(u32::from(ntrans), 5);
        if ntrans > 0 {
            self.write_sb(m.translate_x, ntrans);
            self.write_sb(m.translate_y, ntrans);
        }
        self.align_byte();
    }

    pub fn into_bytes(mut self) -> Vec<u8> {
        self.align_byte();
        self.buf
    }
}

/// Minimum two's-complement bit count required to encode every integer in `vals`.
pub fn min_signed_bits(vals: &[i32]) -> u8 {
    if vals.iter().all(|&v| v == 0) {
        return 0;
    }
    let mut needed = 1u8;
    for &v in vals {
        let b = if v == 0 {
            1
        } else if v > 0 {
            (33 - (v as u32).leading_zeros()) as u8
        } else {
            (33 - (!(v as u32)).leading_zeros()) as u8
        };
        if b > needed {
            needed = b;
        }
    }
    needed
}

/// Single parsed SWF tag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwfTag {
    pub code: u16,
    pub payload: Vec<u8>,
}

/// Parsed SWF / Scaleform GFx movie container.
#[derive(Debug, Clone)]
pub struct SwfMovie {
    pub magic: SwfMagic,
    pub version: u8,
    pub frame_size: SwfRect,
    pub frame_rate: u16,
    pub frame_count: u16,
    pub tags: Vec<SwfTag>,
}

impl SwfMovie {
    /// Parses an `FWS`, `CWS`, `GFX`, or `CFX` byte stream.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 12 {
            return None;
        }
        let magic = SwfMagic::from_bytes(&bytes[0..3])?;
        let version = bytes[3];
        let declared_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        if declared_len < 12 || declared_len > MAX_SWF_UNCOMPRESSED {
            return None;
        }

        let body_owned: Vec<u8>;
        let body: &[u8] = if magic.is_compressed() {
            body_owned = inflate_zlib(&bytes[8..], declared_len.saturating_sub(8))?;
            &body_owned
        } else {
            &bytes[8..]
        };

        let mut reader = BitReader::new(body);
        let frame_size = reader.read_rect()?;
        let frame_rate = reader.read_u16()?;
        let frame_count = reader.read_u16()?;
        let tag_start = reader.byte_offset();
        let tags = parse_tag_stream(body.get(tag_start..)?)?;

        Some(Self {
            magic,
            version,
            frame_size,
            frame_rate,
            frame_count,
            tags,
        })
    }

    /// Re-encodes this movie preserving its original magic (`FWS`/`CWS`/`GFX`/`CFX`).
    pub fn encode(&self) -> Option<Vec<u8>> {
        self.encode_with_magic(self.magic)
    }

    /// Re-encodes this movie using `magic` (compressing via zlib for `CWS`/`CFX`).
    pub fn encode_with_magic(&self, magic: SwfMagic) -> Option<Vec<u8>> {
        let mut w = BitWriter::new();
        w.write_rect(self.frame_size);
        w.write_u16(self.frame_rate);
        w.write_u16(self.frame_count);
        let mut body = w.into_bytes();

        let mut has_end = false;
        for tag in &self.tags {
            write_tag(&mut body, tag.code, &tag.payload);
            if tag.code == TAG_END {
                has_end = true;
                break;
            }
        }
        if !has_end {
            write_tag(&mut body, TAG_END, &[]);
        }

        let uncompressed_len = u32::try_from(8usize.checked_add(body.len())?).ok()?;
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&magic.as_bytes());
        out.push(self.version);
        out.extend_from_slice(&uncompressed_len.to_le_bytes());

        if magic.is_compressed() {
            let packed = deflate_zlib(&body)?;
            out.extend_from_slice(&packed);
        } else {
            out.extend_from_slice(&body);
        }
        Some(out)
    }
}

fn inflate_zlib(input: &[u8], expected_out: usize) -> Option<Vec<u8>> {
    let mut inflate = zlib_rs::Inflate::new(true, 15);
    let mut out = Vec::with_capacity(expected_out.clamp(256, MAX_SWF_UNCOMPRESSED));
    let mut chunk = vec![0u8; 32 * 1024];
    let mut in_pos = 0usize;

    loop {
        let before_in = inflate.total_in() as usize;
        let before_out = inflate.total_out() as usize;
        let status = inflate.decompress(&input[in_pos..], &mut chunk, zlib_rs::InflateFlush::NoFlush);
        let after_in = inflate.total_in() as usize;
        let after_out = inflate.total_out() as usize;
        let produced = after_out.saturating_sub(before_out);
        if out.len().saturating_add(produced) > MAX_SWF_UNCOMPRESSED {
            return None;
        }
        out.extend_from_slice(&chunk[..produced]);
        in_pos = after_in;

        match status {
            Ok(zlib_rs::Status::StreamEnd) => return Some(out),
            Ok(zlib_rs::Status::Ok) => {
                if after_in == before_in && produced == 0 {
                    return None;
                }
            }
            _ => return None,
        }
    }
}

fn deflate_zlib(plain: &[u8]) -> Option<Vec<u8>> {
    let mut buf = vec![0u8; zlib_rs::compress_bound(plain.len()).max(64)];
    let (packed, rc) =
        zlib_rs::compress_slice(&mut buf, plain, zlib_rs::DeflateConfig::new(6));
    if rc != zlib_rs::ReturnCode::Ok {
        return None;
    }
    Some(packed.to_vec())
}

/// Parses a sequential SWF tag stream (top-level or inside `DefineSprite`).
fn parse_tag_stream(data: &[u8]) -> Option<Vec<SwfTag>> {
    let mut pos = 0usize;
    let mut tags = Vec::new();
    while pos + 2 <= data.len() {
        let hdr = u16::from_le_bytes([data[pos], data[pos + 1]]);
        pos += 2;
        let code = hdr >> 6;
        let short_len = usize::from(hdr & 0x3F);
        let len = if short_len == 0x3F {
            if pos + 4 > data.len() {
                return None;
            }
            let long_len =
                u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                    as usize;
            pos += 4;
            long_len
        } else {
            short_len
        };
        if pos.checked_add(len).is_none_or(|end| end > data.len()) {
            return None;
        }
        let payload = data[pos..pos + len].to_vec();
        pos += len;
        tags.push(SwfTag { code, payload });
        if code == TAG_END {
            break;
        }
    }
    Some(tags)
}

fn write_tag(out: &mut Vec<u8>, code: u16, payload: &[u8]) {
    let force_long = matches!(
        code,
        TAG_DEFINE_BITS_LOSSLESS
            | TAG_DEFINE_BITS_JPEG2
            | TAG_DEFINE_BITS_JPEG3
            | TAG_DEFINE_BITS_LOSSLESS2
    );
    if !force_long && payload.len() < 0x3F {
        let hdr = (code << 6) | (payload.len() as u16);
        out.extend_from_slice(&hdr.to_le_bytes());
    } else {
        let hdr = (code << 6) | 0x3F;
        out.extend_from_slice(&hdr.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    }
    out.extend_from_slice(payload);
}

/// Parses `Tag_SymbolClass` (76) or `Tag_ExportAssets` (56) `(char_id, name)` pairs.
fn parse_symbol_table(payload: &[u8]) -> Vec<(u16, String)> {
    let mut r = BitReader::new(payload);
    let Some(count) = r.read_u16() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(usize::from(count).min(4096));
    for _ in 0..count {
        let Some(id) = r.read_u16() else {
            break;
        };
        let Some(name) = r.read_cstr() else {
            break;
        };
        out.push((id, name));
    }
    out
}

/// Extracts `N` from `"Main_Button_<N>"` or package-qualified
/// `"platform_xbsx.input_icons.Main_Button_<N>"` (case-insensitive).
pub fn parse_main_button_id(symbol: &str) -> Option<u32> {
    let lower = symbol.trim().to_ascii_lowercase();
    let tail = lower.rsplit('.').next().unwrap_or(&lower);
    let suffix = tail.strip_prefix("main_button_")?;
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    suffix.parse::<u32>().ok()
}

/// Parsed placement info from `PlaceObject` / `PlaceObject2` / `PlaceObject3`.
#[derive(Debug, Clone)]
struct Placement {
    depth: u16,
    char_id: Option<u16>,
    matrix: SwfMatrix,
}

fn parse_placement(tag: &SwfTag) -> Option<Placement> {
    match tag.code {
        TAG_PLACE_OBJECT => {
            let mut r = BitReader::new(&tag.payload);
            let char_id = r.read_u16()?;
            let depth = r.read_u16()?;
            let matrix = r.read_matrix().unwrap_or_default();
            Some(Placement {
                depth,
                char_id: Some(char_id),
                matrix,
            })
        }
        TAG_PLACE_OBJECT2 => {
            let mut r = BitReader::new(&tag.payload);
            let flags = r.read_u8()?;
            let depth = r.read_u16()?;
            let char_id = if flags & 0x02 != 0 {
                Some(r.read_u16()?)
            } else {
                None
            };
            let matrix = if flags & 0x04 != 0 {
                r.read_matrix().unwrap_or_default()
            } else {
                SwfMatrix::identity()
            };
            Some(Placement {
                depth,
                char_id,
                matrix,
            })
        }
        TAG_PLACE_OBJECT3 => {
            let mut r = BitReader::new(&tag.payload);
            let flags1 = r.read_u8()?;
            let flags2 = r.read_u8()?;
            let depth = r.read_u16()?;
            let has_class_name = flags2 & 0x08 != 0;
            let has_image = flags2 & 0x10 != 0;
            let has_char = flags1 & 0x02 != 0;
            if has_class_name || (has_image && has_char) {
                let _ = r.read_cstr();
            }
            let char_id = if has_char { Some(r.read_u16()?) } else { None };
            let matrix = if flags1 & 0x04 != 0 {
                r.read_matrix().unwrap_or_default()
            } else {
                SwfMatrix::identity()
            };
            Some(Placement {
                depth,
                char_id,
                matrix,
            })
        }
        _ => None,
    }
}

/// Metadata extracted from Scaleform GFx external image / sub-image tags.
#[derive(Debug, Clone)]
struct ExternalImageInfo {
    char_id: u32,
    format: u16,
    width: u16,
    height: u16,
    export_name: String,
    file_name: String,
}

#[derive(Debug, Clone)]
struct SubImageInfo {
    char_id: u16,
    parent_image_id: u16,
    x1: u16,
    y1: u16,
    x2: u16,
    y2: u16,
}

fn parse_external_image(code: u16, payload: &[u8]) -> Option<ExternalImageInfo> {
    let mut r = BitReader::new(payload);
    let char_id = if code == TAG_GFX_DEFINE_EXTERNAL_IMAGE2 {
        r.read_u32()?
    } else {
        u32::from(r.read_u16()?)
    };
    let format = r.read_u16()?;
    let width = r.read_u16()?;
    let height = r.read_u16()?;
    let export_name = r.read_pascal_str().unwrap_or_default();
    let file_name = r.read_pascal_str().unwrap_or_default();
    Some(ExternalImageInfo {
        char_id,
        format,
        width,
        height,
        export_name,
        file_name,
    })
}

fn parse_sub_image(payload: &[u8]) -> Option<SubImageInfo> {
    let mut r = BitReader::new(payload);
    Some(SubImageInfo {
        char_id: r.read_u16()?,
        parent_image_id: r.read_u16()?,
        x1: r.read_u16()?,
        y1: r.read_u16()?,
        x2: r.read_u16()?,
        y2: r.read_u16()?,
    })
}

/// Summary of a parsed `DefineShape*` or `DefineSprite` in the movie.
#[derive(Debug, Clone)]
enum CharDef {
    Shape {
        tag_index: usize,
        tag_code: u16,
        bounds: SwfRect,
    },
    Sprite {
        tag_index: usize,
        frame_count: u16,
        nested_tags: Vec<SwfTag>,
    },
    Bitmap {
        tag_index: usize,
        tag_code: u16,
    },
    Other {
        tag_code: u16,
    },
}

struct MovieIndex {
    defs: HashMap<u16, CharDef>,
    symbols: Vec<(u16, String)>,
    ext_images: Vec<ExternalImageInfo>,
    sub_images: HashMap<u16, SubImageInfo>,
    max_char_id: u16,
}

impl MovieIndex {
    fn build(movie: &SwfMovie) -> Self {
        let mut defs = HashMap::new();
        let mut symbols = Vec::new();
        let mut ext_images = Vec::new();
        let mut sub_images = HashMap::new();
        let mut max_char_id = 0u16;

        let mut note_id = |id: u16| {
            if id > max_char_id {
                max_char_id = id;
            }
        };

        for (idx, tag) in movie.tags.iter().enumerate() {
            match tag.code {
                TAG_DEFINE_SHAPE | TAG_DEFINE_SHAPE2 | TAG_DEFINE_SHAPE3 | TAG_DEFINE_SHAPE4 => {
                    let mut r = BitReader::new(&tag.payload);
                    if let Some(id) = r.read_u16() {
                        note_id(id);
                        let bounds = r.read_rect().unwrap_or_default();
                        defs.insert(
                            id,
                            CharDef::Shape {
                                tag_index: idx,
                                tag_code: tag.code,
                                bounds,
                            },
                        );
                    }
                }
                TAG_DEFINE_SPRITE => {
                    if tag.payload.len() >= 4 {
                        let id = u16::from_le_bytes([tag.payload[0], tag.payload[1]]);
                        let frame_count = u16::from_le_bytes([tag.payload[2], tag.payload[3]]);
                        note_id(id);
                        let nested_tags = parse_tag_stream(&tag.payload[4..]).unwrap_or_default();
                        defs.insert(
                            id,
                            CharDef::Sprite {
                                tag_index: idx,
                                frame_count,
                                nested_tags,
                            },
                        );
                    }
                }
                TAG_DEFINE_BITS
                | TAG_DEFINE_BITS_LOSSLESS
                | TAG_DEFINE_BITS_JPEG2
                | TAG_DEFINE_BITS_JPEG3
                | TAG_DEFINE_BITS_LOSSLESS2 => {
                    if tag.payload.len() >= 2 {
                        let id = u16::from_le_bytes([tag.payload[0], tag.payload[1]]);
                        note_id(id);
                        defs.insert(
                            id,
                            CharDef::Bitmap {
                                tag_index: idx,
                                tag_code: tag.code,
                            },
                        );
                    }
                }
                TAG_SYMBOL_CLASS | TAG_EXPORT_ASSETS => {
                    for (id, name) in parse_symbol_table(&tag.payload) {
                        note_id(id);
                        if !symbols.iter().any(|(i, n)| *i == id && n == &name) {
                            symbols.push((id, name));
                        }
                    }
                }
                TAG_GFX_DEFINE_EXTERNAL_IMAGE | TAG_GFX_DEFINE_EXTERNAL_IMAGE2 => {
                    if let Some(info) = parse_external_image(tag.code, &tag.payload) {
                        if let Ok(id16) = u16::try_from(info.char_id) {
                            note_id(id16);
                        }
                        ext_images.push(info);
                    }
                }
                TAG_GFX_DEFINE_SUB_IMAGE => {
                    if let Some(sub) = parse_sub_image(&tag.payload) {
                        note_id(sub.char_id);
                        note_id(sub.parent_image_id);
                        sub_images.insert(sub.char_id, sub);
                    }
                }
                // Any other common character-defining tag starts with CharacterId: u16.
                7 | 10 | 11 | 14 | 33 | 34 | 37 | 46 | 48 | 60 | 75 | 84 => {
                    if tag.payload.len() >= 2 {
                        let id = u16::from_le_bytes([tag.payload[0], tag.payload[1]]);
                        note_id(id);
                        defs.entry(id).or_insert(CharDef::Other { tag_code: tag.code });
                    }
                }
                _ => {}
            }
        }

        Self {
            defs,
            symbols,
            ext_images,
            sub_images,
            max_char_id,
        }
    }

    fn effective_bounds(&self, char_id: u16, depth: u8) -> SwfRect {
        if depth > 8 {
            return SwfRect::default();
        }
        match self.defs.get(&char_id) {
            Some(CharDef::Shape { bounds, .. }) => *bounds,
            Some(CharDef::Sprite { nested_tags, .. }) => {
                let mut rect = SwfRect::default();
                let mut seen_show = false;
                for tag in nested_tags {
                    if tag.code == TAG_SHOW_FRAME {
                        if rect.is_valid() {
                            break;
                        }
                        seen_show = true;
                        continue;
                    }
                    if let Some(p) = parse_placement(tag)
                        && let Some(cid) = p.char_id
                    {
                        let child = self.effective_bounds(cid, depth + 1);
                        let transformed = p.matrix.transform_rect(child);
                        rect = rect.union(transformed);
                    }
                    if seen_show && rect.is_valid() {
                        break;
                    }
                }
                rect
            }
            _ => SwfRect::default(),
        }
    }

    fn sprite_child_ids(&self, char_id: u16) -> Vec<u16> {
        let mut out = Vec::new();
        if let Some(CharDef::Sprite { nested_tags, .. }) = self.defs.get(&char_id) {
            for tag in nested_tags {
                if let Some(p) = parse_placement(tag)
                    && let Some(cid) = p.char_id
                    && !out.contains(&cid)
                {
                    out.push(cid);
                }
            }
        }
        out
    }
}

/// Encodes a `DefineBitsLossless2` (tag 36, format 5 = 32-bit premultiplied ARGB) payload.
pub fn build_define_bits_lossless2(bitmap_id: u16, img: &RgbaImage) -> Option<Vec<u8>> {
    let w = u16::try_from(img.width).ok()?;
    let h = u16::try_from(img.height).ok()?;
    let argb = img.to_swf_argb_premultiplied();
    let compressed = deflate_zlib(&argb)?;

    let mut payload = Vec::with_capacity(7 + compressed.len());
    payload.extend_from_slice(&bitmap_id.to_le_bytes());
    payload.push(5u8); // BitmapFormat = 5 (32-bit premultiplied ARGB)
    payload.extend_from_slice(&w.to_le_bytes());
    payload.extend_from_slice(&h.to_le_bytes());
    payload.extend_from_slice(&compressed);
    Some(payload)
}

/// Encodes a `DefineShape3` (tag 32) payload drawing `bitmap_id` (size `img_w x img_h` px)
/// across `bounds` (in TWIPS) using a clipped smoothed bitmap fill (`0x41`).
pub fn build_define_shape3_bitmap(
    shape_id: u16,
    bitmap_id: u16,
    img_w: u32,
    img_h: u32,
    bounds: SwfRect,
) -> Vec<u8> {
    let target_w = bounds.width().max(20);
    let target_h = bounds.height().max(20);
    let scale_x = ((f64::from(target_w) / f64::from(img_w.max(1))) * 65536.0).round() as i32;
    let scale_y = ((f64::from(target_h) / f64::from(img_h.max(1))) * 65536.0).round() as i32;

    let bitmap_matrix = SwfMatrix {
        scale_x: scale_x.max(1),
        scale_y: scale_y.max(1),
        rotate_skew0: 0,
        rotate_skew1: 0,
        translate_x: bounds.xmin,
        translate_y: bounds.ymin,
    };

    let mut w = BitWriter::new();
    // ShapeId + ShapeBounds
    w.write_u16(shape_id);
    w.write_rect(bounds);

    // FILLSTYLEARRAY: 1 clipped smoothed bitmap fill (0x41)
    w.write_u8(1);
    w.write_u8(0x41);
    w.write_u16(bitmap_id);
    w.write_matrix(bitmap_matrix);

    // LINESTYLEARRAY: 0 line styles
    w.write_u8(0);

    // NumFillBits = 1, NumLineBits = 0
    w.write_ub(1, 4);
    w.write_ub(0, 4);

    // StyleChangeRecord: MoveTo(bounds.xmin, bounds.ymin), FillStyle1 = 1
    // Clockwise perimeter puts the interior on the RIGHT of every edge (FillStyle1).
    w.write_bit(false); // TypeFlag = 0 (non-edge)
    w.write_bit(false); // StateNewStyles
    w.write_bit(false); // StateLineStyle
    w.write_bit(true); // StateFillStyle1
    w.write_bit(false); // StateFillStyle0
    w.write_bit(true); // StateMoveTo

    let move_bits = min_signed_bits(&[bounds.xmin, bounds.ymin]).min(31);
    w.write_ub(u32::from(move_bits), 5);
    w.write_sb(bounds.xmin, move_bits);
    w.write_sb(bounds.ymin, move_bits);
    w.write_ub(1, 1); // FillStyle1 = 1

    // 4 straight edges closing clockwise: (+w, 0), (0, +h), (-w, 0), (0, -h).
    write_axis_edge(&mut w, target_w, false);
    write_axis_edge(&mut w, target_h, true);
    write_axis_edge(&mut w, -target_w, false);
    write_axis_edge(&mut w, -target_h, true);

    // EndShapeRecord: 6 zero bits
    w.write_ub(0, 6);
    w.into_bytes()
}

fn write_axis_edge(w: &mut BitWriter, delta: i32, vertical: bool) {
    if delta == 0 {
        return;
    }
    let nbits = min_signed_bits(&[delta]).max(2);
    if nbits > 17 {
        let half = delta / 2;
        write_axis_edge(w, half, vertical);
        write_axis_edge(w, delta - half, vertical);
        return;
    }
    w.write_bit(true); // TypeFlag = 1 (edge)
    w.write_bit(true); // StraightFlag = 1 (straight)
    w.write_ub(u32::from(nbits - 2), 4);
    w.write_bit(false); // GeneralLineFlag = 0 (axis-aligned)
    w.write_bit(vertical); // VertLineFlag
    w.write_sb(delta, nbits);
}

/// Encodes a `PlaceObject2` (tag 26) placing `char_id` at `depth` with an identity matrix.
fn build_place_object2_identity(depth: u16, char_id: u16) -> Vec<u8> {
    // Flags: PlaceFlagHasCharacter (0x02) | PlaceFlagHasMatrix (0x04) = 0x06.
    // Wait: verify SWF PlaceObject2 flag bit ordering!
    // In SWF v10 spec (MSB -> LSB inside the byte):
    //   bit 7 (0x80): PlaceFlagHasClipActions
    //   bit 6 (0x40): PlaceFlagHasClipDepth
    //   bit 5 (0x20): PlaceFlagHasName
    //   bit 4 (0x10): PlaceFlagHasRatio
    //   bit 3 (0x08): PlaceFlagHasColorTransform
    //   bit 2 (0x04): PlaceFlagHasMatrix
    //   bit 1 (0x02): PlaceFlagHasCharacter
    //   bit 0 (0x01): PlaceFlagMove
    let mut payload = Vec::with_capacity(6);
    payload.push(0x02 | 0x04);
    payload.extend_from_slice(&depth.to_le_bytes());
    payload.extend_from_slice(&char_id.to_le_bytes());
    payload.push(0x00); // Identity MATRIX: HasScale=0, HasRotate=0, NTranslateBits=0 (0b00000000)
    payload
}

/// Rewrites a `DefineSprite` (tag 39) payload so its display list places `new_shape_id`
/// while preserving its `SpriteId`, `FrameCount`, frame labels, and ActionScript tags.
fn rebuild_sprite_payload(sprite_id: u16, frame_count: u16, orig_nested: &[SwfTag], new_shape_id: u16) -> Vec<u8> {
    let mut payload = Vec::with_capacity(32);
    payload.extend_from_slice(&sprite_id.to_le_bytes());
    payload.extend_from_slice(&frame_count.max(1).to_le_bytes());

    let mut placed = false;
    let mut has_end = false;
    for tag in orig_nested {
        match tag.code {
            // Strip old visual placements & removals so our single replacement icon renders cleanly.
            TAG_PLACE_OBJECT
            | TAG_REMOVE_OBJECT
            | TAG_PLACE_OBJECT2
            | TAG_REMOVE_OBJECT2
            | TAG_PLACE_OBJECT3 => continue,
            TAG_SHOW_FRAME => {
                if !placed {
                    let place = build_place_object2_identity(1, new_shape_id);
                    write_tag(&mut payload, TAG_PLACE_OBJECT2, &place);
                    placed = true;
                }
                write_tag(&mut payload, TAG_SHOW_FRAME, &tag.payload);
            }
            TAG_END => {
                if !placed {
                    let place = build_place_object2_identity(1, new_shape_id);
                    write_tag(&mut payload, TAG_PLACE_OBJECT2, &place);
                    write_tag(&mut payload, TAG_SHOW_FRAME, &[]);
                    placed = true;
                }
                write_tag(&mut payload, TAG_END, &[]);
                has_end = true;
                break;
            }
            _ => {
                write_tag(&mut payload, tag.code, &tag.payload);
            }
        }
    }
    if !has_end {
        if !placed {
            let place = build_place_object2_identity(1, new_shape_id);
            write_tag(&mut payload, TAG_PLACE_OBJECT2, &place);
            write_tag(&mut payload, TAG_SHOW_FRAME, &[]);
        }
        write_tag(&mut payload, TAG_END, &[]);
    }
    payload
}

/// Computes the target TWIPS bounding box for a replacement bitmap `img`
/// given the original icon's TWIPS `orig_rect`.
fn compute_target_rect(orig_rect: SwfRect, img: &RgbaImage) -> SwfRect {
    let fallback = SwfRect {
        xmin: -320,
        xmax: 320,
        ymin: -320,
        ymax: 320,
    };
    let orig = if orig_rect.is_valid() {
        orig_rect
    } else {
        fallback
    };

    // Scaleform `input_icons.gfx` places every icon inside a 64x64 px (0..1280 twips)
    // cell, where shorter icons like LB/RB sit vertically centered inside y=252..1027.
    // Normalize such non-negative 64x64 grid cells to a uniform cap height so TAB/Q
    // match A/B/X/Y visually, and gently clamp ultra-wide pills so inline prompts and
    // hold rings stay balanced.
    let is_64px_cell = orig.xmin >= -40
        && orig.ymin >= -40
        && orig.xmax <= 1320
        && orig.ymax <= 1320
        && orig.width() >= 900;

    let base_h = if is_64px_cell {
        1180
    } else {
        orig.height().max(200)
    };
    let aspect = f64::from(img.width.max(1)) / f64::from(img.height.max(1));
    let (target_w, target_h) = if is_64px_cell {
        let max_w = 1920.0_f64; // ~1.5x standard 64px cell width: crisp wide keycaps without overflow
        let raw_w = f64::from(base_h) * aspect;
        if raw_w > max_w {
            let scaled_h = (max_w / aspect).round().max(200.0) as i32;
            (max_w.round() as i32, scaled_h)
        } else {
            (raw_w.round().max(20.0) as i32, base_h)
        }
    } else {
        let w = (f64::from(base_h) * aspect).round().max(20.0) as i32;
        (w, base_h)
    };

    // Center-pivoted symbol (standard for Flash buttons & hold rings): keep centered on (cx, cy).
    if orig.xmin < -40 && orig.xmax > 40 {
        let cx = (orig.xmin + orig.xmax) / 2;
        let cy = (orig.ymin + orig.ymax) / 2;
        let xmin = cx - target_w / 2;
        let ymin = cy - target_h / 2;
        SwfRect {
            xmin,
            xmax: xmin + target_w,
            ymin,
            ymax: ymin + target_h,
        }
    } else if is_64px_cell {
        // Inside a 0..1280 cell: vertically center around y=640; horizontally center narrow
        // icons inside 0..1280 and left-anchor wider pills at x=0 for clean inline advance.
        let ymin = (1280 - target_h) / 2;
        let xmin = if target_w <= 1280 {
            (1280 - target_w) / 2
        } else {
            0
        };
        SwfRect {
            xmin,
            xmax: xmin + target_w,
            ymin,
            ymax: ymin + target_h,
        }
    } else {
        // Left/top-pivoted inline symbol: preserve origin anchor while expanding width smoothly.
        SwfRect {
            xmin: orig.xmin,
            xmax: orig.xmin + target_w,
            ymin: orig.ymin,
            ymax: orig.ymin + target_h,
        }
    }
}

/// Result of patching a Scaleform `.gfx`/`.swf` icon movie.
#[derive(Debug, Clone)]
pub struct PatchReport {
    pub bytes: Vec<u8>,
    pub replaced: Vec<(u32, String)>,
    pub unmatched_button_ids: Vec<u32>,
}

/// Rewrites every matched `Main_Button_<N>` symbol in `raw` using Style 1
/// KBM glyphs derived from `bindings` and `button_map`.
///
/// Returns `None` if `raw` is not a valid SWF/GFx movie or if zero symbols matched.
pub fn patch_icon_movie(
    raw: &[u8],
    bindings: &MnkBindings,
    button_map: &[(u32, PadAction)],
    icon_height: u32,
) -> Option<PatchReport> {
    let movie = SwfMovie::parse(raw)?;
    let index = MovieIndex::build(&movie);

    let map_lookup: HashMap<u32, PadAction> = button_map.iter().copied().collect();

    struct PendingReplacement {
        button_id: u32,
        symbol_name: String,
        char_id: u16,
        action: PadAction,
    }

    let mut pending = Vec::new();
    let mut unmatched_button_ids = Vec::new();
    let mut seen_chars = HashMap::<u16, usize>::new();

    for (char_id, sym) in &index.symbols {
        let Some(btn_id) = parse_main_button_id(sym) else {
            continue;
        };
        if let Some(&action) = map_lookup.get(&btn_id) {
            if !seen_chars.contains_key(char_id) {
                seen_chars.insert(*char_id, pending.len());
                pending.push(PendingReplacement {
                    button_id: btn_id,
                    symbol_name: sym.clone(),
                    char_id: *char_id,
                    action,
                });
            }
        } else if !unmatched_button_ids.contains(&btn_id) {
            unmatched_button_ids.push(btn_id);
        }
    }

    if pending.is_empty() {
        return None;
    }

    let mut next_id = index.max_char_id.saturating_add(1).max(1);
    let mut alloc_id = || -> Option<u16> {
        let id = next_id;
        next_id = next_id.checked_add(1)?;
        Some(id)
    };

    let mut glyph_cache: HashMap<KeyGlyph, RgbaImage> = HashMap::new();
    // Map original tag index -> replacement sequence of tags.
    let mut tag_replacements: HashMap<usize, Vec<SwfTag>> = HashMap::new();
    let mut replaced = Vec::new();

    for item in pending {
        let glyph = bindings.glyph_for(item.action);
        let img = glyph_cache
            .entry(glyph.clone())
            .or_insert_with(|| render::render_glyph(&glyph, icon_height));
        let orig_bounds = index.effective_bounds(item.char_id, 0);
        let target_rect = compute_target_rect(orig_bounds, img);

        match index.defs.get(&item.char_id) {
            Some(CharDef::Shape { tag_index, .. }) => {
                let Some(bmp_id) = alloc_id() else {
                    continue;
                };
                let Some(bmp_payload) = build_define_bits_lossless2(bmp_id, img) else {
                    continue;
                };
                let shape_payload = build_define_shape3_bitmap(
                    item.char_id,
                    bmp_id,
                    img.width,
                    img.height,
                    target_rect,
                );
                tag_replacements.insert(
                    *tag_index,
                    vec![
                        SwfTag {
                            code: TAG_DEFINE_BITS_LOSSLESS2,
                            payload: bmp_payload,
                        },
                        SwfTag {
                            code: TAG_DEFINE_SHAPE3,
                            payload: shape_payload,
                        },
                    ],
                );
                replaced.push((item.button_id, item.symbol_name));
            }
            Some(CharDef::Sprite {
                tag_index,
                frame_count,
                nested_tags,
            }) => {
                let Some(bmp_id) = alloc_id() else {
                    continue;
                };
                let Some(shape_id) = alloc_id() else {
                    continue;
                };
                let Some(bmp_payload) = build_define_bits_lossless2(bmp_id, img) else {
                    continue;
                };
                let shape_payload = build_define_shape3_bitmap(
                    shape_id,
                    bmp_id,
                    img.width,
                    img.height,
                    target_rect,
                );
                let sprite_payload =
                    rebuild_sprite_payload(item.char_id, *frame_count, nested_tags, shape_id);
                tag_replacements.insert(
                    *tag_index,
                    vec![
                        SwfTag {
                            code: TAG_DEFINE_BITS_LOSSLESS2,
                            payload: bmp_payload,
                        },
                        SwfTag {
                            code: TAG_DEFINE_SHAPE3,
                            payload: shape_payload,
                        },
                        SwfTag {
                            code: TAG_DEFINE_SPRITE,
                            payload: sprite_payload,
                        },
                    ],
                );
                replaced.push((item.button_id, item.symbol_name));
            }
            _ => {}
        }
    }

    if replaced.is_empty() {
        return None;
    }

    let mut new_tags = Vec::with_capacity(movie.tags.len() + replaced.len() * 2);
    for (idx, tag) in movie.tags.into_iter().enumerate() {
        if let Some(seq) = tag_replacements.remove(&idx) {
            new_tags.extend(seq);
        } else {
            new_tags.push(tag);
        }
    }

    let patched_movie = SwfMovie {
        magic: movie.magic,
        version: movie.version,
        frame_size: movie.frame_size,
        frame_rate: movie.frame_rate,
        frame_count: movie.frame_count,
        tags: new_tags,
    };
    let bytes = patched_movie.encode()?;
    Some(PatchReport {
        bytes,
        replaced,
        unmatched_button_ids,
    })
}

/// Quick inspection metadata for logging during `OpenFile`.
#[derive(Debug, Clone)]
pub struct QuickInspect {
    pub magic: SwfMagic,
    pub version: u8,
    pub tag_count: usize,
    pub symbol_count: usize,
    pub main_button_count: usize,
}

/// Fast non-mutating check of a movie buffer for trace logging.
pub fn quick_inspect(raw: &[u8]) -> Option<QuickInspect> {
    let movie = SwfMovie::parse(raw)?;
    let index = MovieIndex::build(&movie);
    let main_button_count = index
        .symbols
        .iter()
        .filter(|(_, s)| parse_main_button_id(s).is_some())
        .count();
    Some(QuickInspect {
        magic: movie.magic,
        version: movie.version,
        tag_count: movie.tags.len(),
        symbol_count: index.symbols.len(),
        main_button_count,
    })
}

/// Stage 0 diagnostic output for a `.gfx`/`.swf` movie.
pub struct ProbeDump {
    pub summary_text: String,
    pub original_sheet_png: Option<Vec<u8>>,
}

/// Builds a complete structural text summary and (when `Main_Button_<N>` symbols
/// are present) a numbered diagnostic contact sheet PNG of the ORIGINAL icons so
/// Stage 0 can visually verify every `Main_Button_<N>` ID with 100% accuracy.
pub fn build_probe_dump(url: &str, raw: &[u8]) -> Option<ProbeDump> {
    let movie = SwfMovie::parse(raw)?;
    let index = MovieIndex::build(&movie);

    let mut out = String::with_capacity(4096);
    let _ = writeln!(out, "URL: {url}");
    let _ = writeln!(
        out,
        "Magic: {} v{} | RawBytes: {} | FrameSize: ({}, {}, {}, {}) ({}x{} px) | FPS: {:.2} | Frames: {} | Tags: {}",
        movie.magic.as_str(),
        movie.version,
        raw.len(),
        movie.frame_size.xmin,
        movie.frame_size.ymin,
        movie.frame_size.xmax,
        movie.frame_size.ymax,
        movie.frame_size.width() / 20,
        movie.frame_size.height() / 20,
        f64::from(movie.frame_rate) / 256.0,
        movie.frame_count,
        movie.tags.len()
    );

    // Tag code histogram.
    let mut hist: BTreeMap<u16, usize> = BTreeMap::new();
    for t in &movie.tags {
        *hist.entry(t.code).or_default() += 1;
    }
    let _ = writeln!(out, "\n--- Tag Histogram ---");
    for (code, count) in &hist {
        let _ = writeln!(out, "  tag {code:4} ({:<24}): {count}", tag_name(*code));
    }

    if !index.ext_images.is_empty() {
        let _ = writeln!(out, "\n--- Scaleform External Images ({}) ---", index.ext_images.len());
        for img in &index.ext_images {
            let _ = writeln!(
                out,
                "  id={} fmt={} {}x{} export={:?} file={:?}",
                img.char_id, img.format, img.width, img.height, img.export_name, img.file_name
            );
        }
    }

    if !index.sub_images.is_empty() {
        let _ = writeln!(out, "\n--- Scaleform SubImages ({}) ---", index.sub_images.len());
        let mut subs: Vec<&SubImageInfo> = index.sub_images.values().collect();
        subs.sort_by_key(|s| s.char_id);
        for s in subs.iter().take(128) {
            let _ = writeln!(
                out,
                "  sub_id={} parent_img={} rect=({}, {}, {}, {}) ({}x{})",
                s.char_id,
                s.parent_image_id,
                s.x1,
                s.y1,
                s.x2,
                s.y2,
                s.x2.saturating_sub(s.x1),
                s.y2.saturating_sub(s.y1)
            );
        }
    }

    let _ = writeln!(out, "\n--- Symbols ({}) ---", index.symbols.len());
    let mut main_buttons: Vec<(u32, u16, String)> = Vec::new();
    for (cid, name) in &index.symbols {
        let kind = match index.defs.get(cid) {
            Some(CharDef::Shape { tag_code, .. }) => format!("Shape(tag {tag_code})"),
            Some(CharDef::Sprite {
                frame_count,
                nested_tags,
                ..
            }) => format!("Sprite(frames={frame_count}, tags={})", nested_tags.len()),
            Some(CharDef::Bitmap { tag_code, .. }) => format!("Bitmap(tag {tag_code})"),
            Some(CharDef::Other { tag_code }) => format!("Other(tag {tag_code})"),
            None => "Unresolved".to_owned(),
        };
        let b = index.effective_bounds(*cid, 0);
        let children = index.sprite_child_ids(*cid);
        let _ = writeln!(
            out,
            "  id={cid:4} name={name:<32} kind={kind:<26} twips=({}, {}, {}, {}) px=({}x{}) children={children:?}",
            b.xmin,
            b.ymin,
            b.xmax,
            b.ymax,
            b.width() / 20,
            b.height() / 20
        );
        if let Some(btn_id) = parse_main_button_id(name) {
            main_buttons.push((btn_id, *cid, name.clone()));
        }
    }

    main_buttons.sort_by_key(|(n, _, _)| *n);
    main_buttons.dedup_by_key(|(n, _, _)| *n);

    let original_sheet_png = if !main_buttons.is_empty() {
        let sheet = render_original_contact_sheet(&movie, &index, &main_buttons);
        render::encode_png(&sheet)
    } else {
        None
    };

    Some(ProbeDump {
        summary_text: out,
        original_sheet_png,
    })
}

/// Renders a Style 1 KBM preview sheet covering every standard action for visual QA.
pub fn render_kbm_preview_sheet(bindings: &MnkBindings) -> Option<Vec<u8>> {
    let items: &[(&str, PadAction)] = &[
        ("A", PadAction::A),
        ("B", PadAction::B),
        ("X", PadAction::X),
        ("Y", PadAction::Y),
        ("LB", PadAction::Lb),
        ("RB", PadAction::Rb),
        ("LT", PadAction::Lt),
        ("RT", PadAction::Rt),
        ("LS", PadAction::LsClick),
        ("RS", PadAction::RsClick),
        ("MENU", PadAction::Menu),
        ("VIEW", PadAction::View),
        ("UP", PadAction::DpadUp),
        ("DN", PadAction::DpadDown),
        ("LT", PadAction::DpadLeft),
        ("RT", PadAction::DpadRight),
        ("DPAD", PadAction::DpadAll),
        ("MOVE", PadAction::LsMove),
        ("LS U", PadAction::LsUp),
        ("LOOK", PadAction::RsLook),
        ("L+R", PadAction::LbRb),
        ("LT+RT", PadAction::LtRt),
    ];

    let cols = 6u32;
    let rows = (items.len() as u32).div_ceil(cols);
    let cell_w = 180u32;
    let cell_h = 128u32;
    let mut sheet = RgbaImage::new_filled(cols * cell_w, rows * cell_h, [24, 32, 48, 255]);

    for (idx, &(label, action)) in items.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = col * cell_w;
        let oy = row * cell_h;

        draw_cell_border(&mut sheet, ox, oy, cell_w, cell_h, [51, 65, 85, 255]);
        render::draw_label(
            &mut sheet,
            label,
            ox as f32 + 10.0,
            oy as f32 + 8.0,
            14.0,
            [203, 213, 225, 255],
        );

        let glyph = bindings.glyph_for(action);
        let icon = render::render_glyph(&glyph, 72);
        let max_w = (cell_w - 16) as i32;
        let draw_x = ox as i32 + ((cell_w as i32 - icon.width.min(max_w as u32) as i32) / 2);
        let draw_y = oy as i32 + 34 + ((cell_h as i32 - 40 - icon.height as i32) / 2);
        sheet.blit_over(&icon, draw_x, draw_y);
    }
    render::encode_png(&sheet)
}

/// Renders every original `Main_Button_<N>` symbol onto a labeled diagnostic contact sheet.
fn render_original_contact_sheet(
    movie: &SwfMovie,
    index: &MovieIndex,
    buttons: &[(u32, u16, String)],
) -> RgbaImage {
    let cols = 8u32;
    let rows = (buttons.len() as u32).div_ceil(cols).max(1);
    let cell_w = 128u32;
    let cell_h = 148u32;
    let mut sheet = RgbaImage::new_filled(cols * cell_w, rows * cell_h, [24, 32, 48, 255]);

    for (i, &(btn_id, cid, _)) in buttons.iter().enumerate() {
        let col = (i as u32) % cols;
        let row = (i as u32) / cols;
        let ox = col * cell_w;
        let oy = row * cell_h;

        draw_cell_border(&mut sheet, ox, oy, cell_w, cell_h, [51, 65, 85, 255]);
        render::draw_label(
            &mut sheet,
            &format!("#{btn_id}"),
            ox as f32 + 8.0,
            oy as f32 + 8.0,
            15.0,
            [248, 250, 252, 255],
        );

        let tile = rasterize_original_character(movie, index, cid, 96, 96);
        sheet.blit_over(&tile, (ox + 16) as i32, (oy + 36) as i32);
    }
    sheet
}

fn draw_cell_border(img: &mut RgbaImage, ox: u32, oy: u32, w: u32, h: u32, color: [u8; 4]) {
    for x in ox..(ox + w) {
        img.blend_pixel(x as i32, oy as i32, color);
        img.blend_pixel(x as i32, (oy + h - 1) as i32, color);
    }
    for y in oy..(oy + h) {
        img.blend_pixel(ox as i32, y as i32, color);
        img.blend_pixel((ox + w - 1) as i32, y as i32, color);
    }
}

/// Diagnostic rasterizer for original SWF `DefineShape/2/3/4` vectors or
/// `DefineBitsLossless/2` bitmaps inside a `Main_Button_<N>` symbol.
fn rasterize_original_character(
    movie: &SwfMovie,
    index: &MovieIndex,
    char_id: u16,
    tile_w: u32,
    tile_h: u32,
) -> RgbaImage {
    let mut shapes: Vec<(usize, u16, SwfMatrix)> = Vec::new();
    collect_placed_shapes(index, char_id, SwfMatrix::identity(), 0, &mut shapes);

    let bounds = index.effective_bounds(char_id, 0);
    let mut tile = RgbaImage::new_transparent(tile_w, tile_h);
    if !bounds.is_valid() || shapes.is_empty() {
        return tile;
    }

    let pad = 6.0_f32;
    let scale_x = (tile_w as f32 - 2.0 * pad) / (bounds.width().max(1) as f32);
    let scale_y = (tile_h as f32 - 2.0 * pad) / (bounds.height().max(1) as f32);
    let scale = scale_x.min(scale_y);
    let draw_w = bounds.width() as f32 * scale;
    let draw_h = bounds.height() as f32 * scale;
    let off_x = (tile_w as f32 - draw_w) * 0.5 - bounds.xmin as f32 * scale;
    let off_y = (tile_h as f32 - draw_h) * 0.5 - bounds.ymin as f32 * scale;

    let mut bitmap_refs: Vec<u16> = Vec::new();
    for (tag_idx, tag_code, mat) in shapes {
        if let Some(tag) = movie.tags.get(tag_idx)
            && let Some(parsed) = parse_shape_geometry(tag_code, &tag.payload)
        {
            for fill in &parsed.fills {
                if let ParsedFill::Bitmap(bid) = fill
                    && !bitmap_refs.contains(bid)
                {
                    bitmap_refs.push(*bid);
                }
            }
            rasterize_parsed_shape(&mut tile, &parsed, mat, scale, off_x, off_y);
        }
    }

    // If the shape referenced an embedded lossless bitmap, blit it cleanly; if external, stamp ID.
    if let Some(&bid) = bitmap_refs.first() {
        if let Some(bmp) = decode_embedded_lossless(movie, index, bid) {
            blit_scaled(&mut tile, &bmp, 4, 4, tile_w - 8, tile_h - 8);
        } else if let Some(sub) = index.sub_images.get(&bid) {
            render::draw_label(
                &mut tile,
                &format!("S{}", sub.char_id),
                6.0,
                38.0,
                14.0,
                [250, 204, 21, 255],
            );
        }
    }

    tile
}

fn collect_placed_shapes(
    index: &MovieIndex,
    char_id: u16,
    mat: SwfMatrix,
    depth: u8,
    out: &mut Vec<(usize, u16, SwfMatrix)>,
) {
    if depth > 8 {
        return;
    }
    match index.defs.get(&char_id) {
        Some(CharDef::Shape {
            tag_index,
            tag_code,
            ..
        }) => {
            out.push((*tag_index, *tag_code, mat));
        }
        Some(CharDef::Sprite { nested_tags, .. }) => {
            let mut placed: Vec<(u16, u16, SwfMatrix)> = Vec::new();
            for tag in nested_tags {
                if tag.code == TAG_SHOW_FRAME && !placed.is_empty() {
                    break;
                }
                if let Some(p) = parse_placement(tag)
                    && let Some(cid) = p.char_id
                {
                    placed.push((p.depth, cid, mat.concat(p.matrix)));
                }
            }
            placed.sort_by_key(|(d, _, _)| *d);
            for (_, cid, child_mat) in placed {
                collect_placed_shapes(index, cid, child_mat, depth + 1, out);
            }
        }
        _ => {}
    }
}

#[derive(Clone, Copy)]
enum ParsedFill {
    Solid([u8; 4]),
    Bitmap(u16),
}

struct ParsedEdge {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    fill0: u16,
    fill1: u16,
    line: u16,
}

struct ParsedShape {
    fills: Vec<ParsedFill>,
    lines: Vec<[u8; 4]>,
    edges: Vec<ParsedEdge>,
}

fn parse_shape_geometry(tag_code: u16, payload: &[u8]) -> Option<ParsedShape> {
    let mut r = BitReader::new(payload);
    let _shape_id = r.read_u16()?;
    let _bounds = r.read_rect()?;
    if tag_code == TAG_DEFINE_SHAPE4 {
        let _edge_bounds = r.read_rect()?;
        let _flags = r.read_u8()?;
    }

    let has_alpha = matches!(tag_code, TAG_DEFINE_SHAPE3 | TAG_DEFINE_SHAPE4);
    let allow_ext_count = tag_code != TAG_DEFINE_SHAPE;
    let is_shape4 = tag_code == TAG_DEFINE_SHAPE4;

    let mut fills = read_fill_styles(&mut r, has_alpha, allow_ext_count)?;
    let mut lines = read_line_styles(&mut r, has_alpha, allow_ext_count, is_shape4)?;

    let mut num_fill_bits = r.read_ub(4)? as u8;
    let mut num_line_bits = r.read_ub(4)? as u8;
    let mut fill_base = 0u16;
    let mut line_base = 0u16;

    let mut cur_x = 0i32;
    let mut cur_y = 0i32;
    let mut fill0 = 0u16;
    let mut fill1 = 0u16;
    let mut line = 0u16;
    let mut edges = Vec::new();

    for _ in 0..20_000 {
        let Some(is_edge) = r.read_bit() else {
            break;
        };
        if !is_edge {
            let new_styles = r.read_bit()?;
            let has_line = r.read_bit()?;
            let has_fill1 = r.read_bit()?;
            let has_fill0 = r.read_bit()?;
            let has_move = r.read_bit()?;
            if !(new_styles || has_line || has_fill1 || has_fill0 || has_move) {
                break; // EndShapeRecord
            }
            if has_move {
                let nbits = r.read_ub(5)? as u8;
                cur_x = r.read_sb(nbits)?;
                cur_y = r.read_sb(nbits)?;
            }
            if has_fill0 {
                let f = r.read_ub(num_fill_bits)? as u16;
                fill0 = if f == 0 { 0 } else { fill_base + f };
            }
            if has_fill1 {
                let f = r.read_ub(num_fill_bits)? as u16;
                fill1 = if f == 0 { 0 } else { fill_base + f };
            }
            if has_line {
                let l = r.read_ub(num_line_bits)? as u16;
                line = if l == 0 { 0 } else { line_base + l };
            }
            if new_styles && allow_ext_count {
                fill_base = fills.len() as u16;
                line_base = lines.len() as u16;
                let more_fills = read_fill_styles(&mut r, has_alpha, allow_ext_count)?;
                let more_lines = read_line_styles(&mut r, has_alpha, allow_ext_count, is_shape4)?;
                fills.extend(more_fills);
                lines.extend(more_lines);
                num_fill_bits = r.read_ub(4)? as u8;
                num_line_bits = r.read_ub(4)? as u8;
            }
        } else {
            let straight = r.read_bit()?;
            let nbits = (r.read_ub(4)? as u8) + 2;
            if straight {
                let general = r.read_bit()?;
                let (dx, dy) = if general {
                    (r.read_sb(nbits)?, r.read_sb(nbits)?)
                } else if r.read_bit()? {
                    (0, r.read_sb(nbits)?)
                } else {
                    (r.read_sb(nbits)?, 0)
                };
                let nx = cur_x + dx;
                let ny = cur_y + dy;
                edges.push(ParsedEdge {
                    x0: cur_x as f32,
                    y0: cur_y as f32,
                    x1: nx as f32,
                    y1: ny as f32,
                    fill0,
                    fill1,
                    line,
                });
                cur_x = nx;
                cur_y = ny;
            } else {
                let cdx = r.read_sb(nbits)?;
                let cdy = r.read_sb(nbits)?;
                let adx = r.read_sb(nbits)?;
                let ady = r.read_sb(nbits)?;
                let cx = (cur_x + cdx) as f32;
                let cy = (cur_y + cdy) as f32;
                let ex = (cur_x + cdx + adx) as f32;
                let ey = (cur_y + cdy + ady) as f32;
                let sx = cur_x as f32;
                let sy = cur_y as f32;
                let steps = 6u32;
                let mut px = sx;
                let mut py = sy;
                for s in 1..=steps {
                    let t = s as f32 / steps as f32;
                    let omt = 1.0 - t;
                    let qx = omt * omt * sx + 2.0 * omt * t * cx + t * t * ex;
                    let qy = omt * omt * sy + 2.0 * omt * t * cy + t * t * ey;
                    edges.push(ParsedEdge {
                        x0: px,
                        y0: py,
                        x1: qx,
                        y1: qy,
                        fill0,
                        fill1,
                        line,
                    });
                    px = qx;
                    py = qy;
                }
                cur_x = cur_x + cdx + adx;
                cur_y = cur_y + cdy + ady;
            }
        }
    }

    Some(ParsedShape {
        fills,
        lines,
        edges,
    })
}

fn read_rgb_or_rgba(r: &mut BitReader<'_>, has_alpha: bool) -> Option<[u8; 4]> {
    let red = r.read_u8()?;
    let green = r.read_u8()?;
    let blue = r.read_u8()?;
    let alpha = if has_alpha { r.read_u8()? } else { 255 };
    Some([red, green, blue, alpha])
}

fn read_one_fill_style(r: &mut BitReader<'_>, has_alpha: bool) -> Option<ParsedFill> {
    let kind = r.read_u8()?;
    match kind {
        0x00 => Some(ParsedFill::Solid(read_rgb_or_rgba(r, has_alpha)?)),
        0x10 | 0x12 | 0x13 => {
            let _ = r.read_matrix()?;
            let grad_hdr = r.read_u8()?;
            let count = usize::from(grad_hdr & 0x0F);
            let mut first = [220, 220, 220, 255];
            for i in 0..count {
                let _ratio = r.read_u8()?;
                let c = read_rgb_or_rgba(r, has_alpha)?;
                if i == 0 {
                    first = c;
                }
            }
            if kind == 0x13 {
                let _focal = r.read_i16()?;
            }
            Some(ParsedFill::Solid(first))
        }
        0x40..=0x43 => {
            let bid = r.read_u16()?;
            let _ = r.read_matrix()?;
            Some(ParsedFill::Bitmap(bid))
        }
        _ => None,
    }
}

fn read_fill_styles(
    r: &mut BitReader<'_>,
    has_alpha: bool,
    allow_ext: bool,
) -> Option<Vec<ParsedFill>> {
    let mut count = usize::from(r.read_u8()?);
    if count == 0xFF && allow_ext {
        count = usize::from(r.read_u16()?);
    }
    let mut out = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        out.push(read_one_fill_style(r, has_alpha)?);
    }
    Some(out)
}

fn read_line_styles(
    r: &mut BitReader<'_>,
    has_alpha: bool,
    allow_ext: bool,
    is_shape4: bool,
) -> Option<Vec<[u8; 4]>> {
    let mut count = usize::from(r.read_u8()?);
    if count == 0xFF && allow_ext {
        count = usize::from(r.read_u16()?);
    }
    let mut out = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        let _width = r.read_u16()?;
        if is_shape4 {
            let _start_cap = r.read_ub(2)?;
            let join_style = r.read_ub(2)?;
            let has_fill = r.read_bit()?;
            let _no_hscale = r.read_bit()?;
            let _no_vscale = r.read_bit()?;
            let _pixel_hint = r.read_bit()?;
            let _reserved = r.read_ub(5)?;
            let _no_close = r.read_bit()?;
            let _end_cap = r.read_ub(2)?;
            if join_style == 2 {
                let _miter = r.read_u16()?;
            }
            if has_fill {
                let fill = read_one_fill_style(r, true)?;
                out.push(match fill {
                    ParsedFill::Solid(c) => c,
                    ParsedFill::Bitmap(_) => [240, 240, 240, 255],
                });
            } else {
                out.push(read_rgb_or_rgba(r, true)?);
            }
        } else {
            out.push(read_rgb_or_rgba(r, has_alpha)?);
        }
    }
    Some(out)
}

/// Simple scanline rasterizer for Stage 0 diagnostic visualization of original icons.
fn rasterize_parsed_shape(
    tile: &mut RgbaImage,
    shape: &ParsedShape,
    mat: SwfMatrix,
    scale: f32,
    off_x: f32,
    off_y: f32,
) {
    let to_px = |x: f32, y: f32| -> (f32, f32) {
        let (tx, ty) = mat.transform_point(x.round() as i32, y.round() as i32);
        (tx as f32 * scale + off_x, ty as f32 * scale + off_y)
    };

    // Transform all edges once.
    let mut tedges = Vec::with_capacity(shape.edges.len());
    for e in &shape.edges {
        let (x0, y0) = to_px(e.x0, e.y0);
        let (x1, y1) = to_px(e.x1, e.y1);
        tedges.push((x0, y0, x1, y1, e.fill0, e.fill1, e.line));
    }

    // Even-odd scanline fill per solid fill style index (1-based).
    for (fi_zero, fill) in shape.fills.iter().enumerate() {
        let ParsedFill::Solid(color) = *fill else {
            continue;
        };
        let fi = (fi_zero + 1) as u16;
        let mut xs = Vec::new();
        for y in 0..tile.height {
            let py = y as f32 + 0.5;
            xs.clear();
            for &(x0, y0, x1, y1, f0, f1, _) in &tedges {
                if f0 != fi && f1 != fi {
                    continue;
                }
                if (y0 <= py && y1 > py) || (y1 <= py && y0 > py) {
                    let t = (py - y0) / (y1 - y0);
                    xs.push(x0 + t * (x1 - x0));
                }
            }
            if xs.len() < 2 {
                continue;
            }
            xs.sort_by(f32::total_cmp);
            for span in xs.chunks_exact(2) {
                let x_start = span[0].floor().max(0.0) as i32;
                let x_end = span[1].ceil().min(tile.width as f32) as i32;
                for x in x_start..x_end {
                    tile.blend_pixel(x, y as i32, color);
                }
            }
        }
    }

    // Draw stroked line edges on top.
    for &(x0, y0, x1, y1, _, _, line) in &tedges {
        if line == 0 {
            continue;
        }
        let col = shape
            .lines
            .get((line - 1) as usize)
            .copied()
            .unwrap_or([240, 240, 240, 255]);
        draw_line_simple(tile, x0, y0, x1, y1, col);
    }
}

fn draw_line_simple(tile: &mut RgbaImage, x0: f32, y0: f32, x1: f32, y1: f32, col: [u8; 4]) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil().max(1.0) as u32;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = (x0 + (x1 - x0) * t).round() as i32;
        let y = (y0 + (y1 - y0) * t).round() as i32;
        tile.blend_pixel(x, y, col);
    }
}

fn decode_embedded_lossless(movie: &SwfMovie, index: &MovieIndex, bmp_id: u16) -> Option<RgbaImage> {
    let CharDef::Bitmap {
        tag_index,
        tag_code,
    } = index.defs.get(&bmp_id)?
    else {
        return None;
    };
    if *tag_code != TAG_DEFINE_BITS_LOSSLESS && *tag_code != TAG_DEFINE_BITS_LOSSLESS2 {
        return None;
    }
    let payload = &movie.tags.get(*tag_index)?.payload;
    if payload.len() < 7 {
        return None;
    }
    let fmt = payload[2];
    let w = u32::from(u16::from_le_bytes([payload[3], payload[4]]));
    let h = u32::from(u16::from_le_bytes([payload[5], payload[6]]));
    if fmt != 5 || w == 0 || h == 0 || w > 4096 || h > 4096 {
        return None;
    }
    let argb = inflate_zlib(&payload[7..], (w as usize) * (h as usize) * 4)?;
    if argb.len() < (w as usize) * (h as usize) * 4 {
        return None;
    }
    let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for px in argb.chunks_exact(4).take((w * h) as usize) {
        let a = if *tag_code == TAG_DEFINE_BITS_LOSSLESS2 {
            px[0]
        } else {
            255
        };
        if a == 0 {
            rgba.extend_from_slice(&[0, 0, 0, 0]);
        } else if a == 255 {
            rgba.extend_from_slice(&[px[1], px[2], px[3], 255]);
        } else {
            let unpremul = |c: u8| -> u8 { ((u16::from(c) * 255) / u16::from(a)).min(255) as u8 };
            rgba.extend_from_slice(&[unpremul(px[1]), unpremul(px[2]), unpremul(px[3]), a]);
        }
    }
    Some(RgbaImage {
        width: w,
        height: h,
        rgba,
    })
}

fn blit_scaled(dst: &mut RgbaImage, src: &RgbaImage, dx: u32, dy: u32, dw: u32, dh: u32) {
    if src.width == 0 || src.height == 0 || dw == 0 || dh == 0 {
        return;
    }
    let scale = (dw as f32 / src.width as f32).min(dh as f32 / src.height as f32);
    let out_w = ((src.width as f32 * scale).round() as u32).max(1);
    let out_h = ((src.height as f32 * scale).round() as u32).max(1);
    let ox = dx + (dw - out_w) / 2;
    let oy = dy + (dh - out_h) / 2;
    for y in 0..out_h {
        let sy = ((y as f32 / out_h as f32) * src.height as f32)
            .floor()
            .min((src.height - 1) as f32) as u32;
        for x in 0..out_w {
            let sx = ((x as f32 / out_w as f32) * src.width as f32)
                .floor()
                .min((src.width - 1) as f32) as u32;
            let idx = ((sy * src.width + sx) * 4) as usize;
            dst.blend_pixel(
                (ox + x) as i32,
                (oy + y) as i32,
                [
                    src.rgba[idx],
                    src.rgba[idx + 1],
                    src.rgba[idx + 2],
                    src.rgba[idx + 3],
                ],
            );
        }
    }
}

fn tag_name(code: u16) -> &'static str {
    match code {
        TAG_END => "End",
        TAG_SHOW_FRAME => "ShowFrame",
        TAG_DEFINE_SHAPE => "DefineShape",
        TAG_PLACE_OBJECT => "PlaceObject",
        TAG_REMOVE_OBJECT => "RemoveObject",
        TAG_DEFINE_BITS => "DefineBits",
        9 => "SetBackgroundColor",
        10 => "DefineFont",
        12 => "DoAction",
        TAG_DEFINE_BITS_LOSSLESS => "DefineBitsLossless",
        TAG_DEFINE_BITS_JPEG2 => "DefineBitsJPEG2",
        TAG_DEFINE_SHAPE2 => "DefineShape2",
        TAG_PLACE_OBJECT2 => "PlaceObject2",
        TAG_REMOVE_OBJECT2 => "RemoveObject2",
        TAG_DEFINE_SHAPE3 => "DefineShape3",
        TAG_DEFINE_BITS_JPEG3 => "DefineBitsJPEG3",
        TAG_DEFINE_BITS_LOSSLESS2 => "DefineBitsLossless2",
        37 => "DefineEditText",
        TAG_DEFINE_SPRITE => "DefineSprite",
        43 => "FrameLabel",
        TAG_EXPORT_ASSETS => "ExportAssets",
        59 => "DoInitAction",
        69 => "FileAttributes",
        TAG_PLACE_OBJECT3 => "PlaceObject3",
        72 => "DoABCTag",
        75 => "DefineFont3",
        TAG_SYMBOL_CLASS => "SymbolClass",
        82 => "DoABC",
        TAG_DEFINE_SHAPE4 => "DefineShape4",
        TAG_GFX_EXPORTER_INFO => "GFx::ExporterInfo",
        TAG_GFX_DEFINE_EXTERNAL_IMAGE => "GFx::DefineExternalImage",
        1002 => "GFx::FontTextureInfo",
        1003 => "GFx::DefineExternalGradient",
        1004 => "GFx::DefineGradientMap",
        1005 => "GFx::DefineCompactedFont",
        TAG_GFX_DEFINE_SUB_IMAGE => "GFx::DefineSubImage",
        TAG_GFX_DEFINE_EXTERNAL_IMAGE2 => "GFx::DefineExternalImage2",
        _ => "Other",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: builds a minimal solid-color `DefineShape3` rectangle for synthetic tests.
    fn synthetic_rect_shape3(shape_id: u16, bounds: SwfRect) -> SwfTag {
        let mut w = BitWriter::new();
        w.write_u16(shape_id);
        w.write_rect(bounds);
        w.write_u8(1); // 1 fill style
        w.write_u8(0x00); // solid fill
        w.write_bytes(&[0x22, 0xC5, 0x5E, 0xFF]); // green RGBA
        w.write_u8(0); // 0 line styles
        w.write_ub(1, 4);
        w.write_ub(0, 4);
        w.write_bit(false);
        w.write_bit(false);
        w.write_bit(false);
        w.write_bit(true); // FillStyle1
        w.write_bit(false);
        w.write_bit(true); // MoveTo
        let mb = min_signed_bits(&[bounds.xmin, bounds.ymin]).min(31);
        w.write_ub(u32::from(mb), 5);
        w.write_sb(bounds.xmin, mb);
        w.write_sb(bounds.ymin, mb);
        w.write_ub(1, 1);
        write_axis_edge(&mut w, bounds.width(), false);
        write_axis_edge(&mut w, bounds.height(), true);
        write_axis_edge(&mut w, -bounds.width(), false);
        write_axis_edge(&mut w, -bounds.height(), true);
        w.write_ub(0, 6);
        SwfTag {
            code: TAG_DEFINE_SHAPE3,
            payload: w.into_bytes(),
        }
    }

    fn synthetic_symbol_class(entries: &[(u16, &str)]) -> SwfTag {
        let mut p = Vec::new();
        p.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for &(id, name) in entries {
            p.extend_from_slice(&id.to_le_bytes());
            p.extend_from_slice(name.as_bytes());
            p.push(0);
        }
        SwfTag {
            code: TAG_SYMBOL_CLASS,
            payload: p,
        }
    }

    fn synthetic_sprite(sprite_id: u16, child_shape_id: u16) -> SwfTag {
        let mut p = Vec::new();
        p.extend_from_slice(&sprite_id.to_le_bytes());
        p.extend_from_slice(&1u16.to_le_bytes()); // 1 frame
        let place = build_place_object2_identity(1, child_shape_id);
        write_tag(&mut p, TAG_PLACE_OBJECT2, &place);
        write_tag(&mut p, TAG_SHOW_FRAME, &[]);
        write_tag(&mut p, TAG_END, &[]);
        SwfTag {
            code: TAG_DEFINE_SPRITE,
            payload: p,
        }
    }

    #[test]
    fn bit_reader_writer_round_trips_rect_and_matrix() {
        let rect = SwfRect {
            xmin: -320,
            xmax: 320,
            ymin: -480,
            ymax: 480,
        };
        let mat = SwfMatrix {
            scale_x: (20 << 16) + 123,
            scale_y: (10 << 16) - 45,
            rotate_skew0: 0,
            rotate_skew1: 0,
            translate_x: -640,
            translate_y: 320,
        };
        let mut w = BitWriter::new();
        w.write_rect(rect);
        w.write_matrix(mat);
        let bytes = w.into_bytes();

        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read_rect(), Some(rect));
        assert_eq!(r.read_matrix(), Some(mat));
    }

    #[test]
    fn swf_and_gfx_all_four_magics_round_trip() {
        let movie = SwfMovie {
            magic: SwfMagic::Gfx,
            version: 10,
            frame_size: SwfRect {
                xmin: 0,
                xmax: 12800,
                ymin: 0,
                ymax: 7200,
            },
            frame_rate: 60 << 8,
            frame_count: 1,
            tags: vec![
                synthetic_rect_shape3(
                    1,
                    SwfRect {
                        xmin: -320,
                        xmax: 320,
                        ymin: -320,
                        ymax: 320,
                    },
                ),
                synthetic_symbol_class(&[(1, "Main_Button_30")]),
                SwfTag {
                    code: TAG_SHOW_FRAME,
                    payload: Vec::new(),
                },
                SwfTag {
                    code: TAG_END,
                    payload: Vec::new(),
                },
            ],
        };

        for magic in [SwfMagic::Fws, SwfMagic::Cws, SwfMagic::Gfx, SwfMagic::Cfx] {
            let encoded = movie.encode_with_magic(magic).expect("encode succeeds");
            assert_eq!(&encoded[0..3], &magic.as_bytes());
            let decoded = SwfMovie::parse(&encoded).expect("decode succeeds");
            assert_eq!(decoded.magic, magic);
            assert_eq!(decoded.version, 10);
            assert_eq!(decoded.frame_size, movie.frame_size);
            assert_eq!(decoded.tags.len(), movie.tags.len());
        }
    }

    #[test]
    fn patch_icon_movie_replaces_direct_shape_and_sprite_symbols() {
        let bounds = SwfRect {
            xmin: -320,
            xmax: 320,
            ymin: -320,
            ymax: 320,
        };
        let movie = SwfMovie {
            magic: SwfMagic::Cfx,
            version: 10,
            frame_size: SwfRect {
                xmin: 0,
                xmax: 12800,
                ymin: 0,
                ymax: 7200,
            },
            frame_rate: 60 << 8,
            frame_count: 1,
            tags: vec![
                // Direct shape symbol: Main_Button_30 (A -> SHIFT)
                synthetic_rect_shape3(10, bounds),
                // Sprite-wrapped symbol: Main_Button_33 (Y -> F)
                synthetic_rect_shape3(11, bounds),
                synthetic_sprite(12, 11),
                // Unmatched button symbol stays untouched
                synthetic_rect_shape3(13, bounds),
                synthetic_symbol_class(&[
                    (10, "Main_Button_30"),
                    (12, "Main_Button_33"),
                    (13, "Main_Button_99"),
                ]),
                SwfTag {
                    code: TAG_SHOW_FRAME,
                    payload: Vec::new(),
                },
                SwfTag {
                    code: TAG_END,
                    payload: Vec::new(),
                },
            ],
        };
        let raw = movie.encode().unwrap();
        let bindings = MnkBindings::shipped_defaults();
        let map = [(30, PadAction::A), (33, PadAction::Y)];

        let report = patch_icon_movie(&raw, &bindings, &map, 48).expect("patched");
        assert_eq!(report.replaced.len(), 2);
        assert_eq!(report.unmatched_button_ids, vec![99]);

        // Re-parse patched CFX movie and verify structural integrity.
        let patched = SwfMovie::parse(&report.bytes).expect("re-parse patched CFX");
        assert_eq!(patched.magic, SwfMagic::Cfx);

        let lossless_count = patched
            .tags
            .iter()
            .filter(|t| t.code == TAG_DEFINE_BITS_LOSSLESS2)
            .count();
        assert_eq!(lossless_count, 2, "must inject 2 DefineBitsLossless2 bitmaps");

        // Verify direct shape 10 now uses clipped smoothed bitmap fill (0x41) and widened bounds for SHIFT.
        let shape10 = patched
            .tags
            .iter()
            .find(|t| {
                t.code == TAG_DEFINE_SHAPE3
                    && t.payload.len() >= 2
                    && u16::from_le_bytes([t.payload[0], t.payload[1]]) == 10
            })
            .expect("shape 10 preserved");
        let mut r = BitReader::new(&shape10.payload);
        assert_eq!(r.read_u16(), Some(10));
        let new_bounds = r.read_rect().unwrap();
        assert_eq!(new_bounds.height(), 640);
        assert!(new_bounds.width() > 640, "SHIFT pill must preserve wide aspect ratio");
        assert_eq!(r.read_u8(), Some(1)); // 1 fill style
        assert_eq!(r.read_u8(), Some(0x41)); // clipped smoothed bitmap fill

        // Verify sprite 12 still exists and places a newly allocated shape ID.
        let sprite12 = patched
            .tags
            .iter()
            .find(|t| {
                t.code == TAG_DEFINE_SPRITE
                    && t.payload.len() >= 4
                    && u16::from_le_bytes([t.payload[0], t.payload[1]]) == 12
            })
            .expect("sprite 12 preserved");
        let nested = parse_tag_stream(&sprite12.payload[4..]).unwrap();
        let placed = nested
            .iter()
            .find_map(parse_placement)
            .expect("sprite places new shape");
        assert!(placed.char_id.unwrap() > 13, "sprite must place newly allocated shape ID");

        // Also verify Stage 0 probe dump & preview sheet work cleanly on the synthetic movie.
        let probe = build_probe_dump("gamepad_icons_test.gfx", &raw).expect("probe dump");
        assert!(probe.summary_text.contains("Main_Button_30"));
        assert!(probe.original_sheet_png.is_some());
        assert!(render_kbm_preview_sheet(&bindings).is_some());
    }
}
