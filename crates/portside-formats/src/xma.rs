//! XMA2, the console's hardware audio codec: mono or stereo WMA Pro frames of
//! 512 samples per channel, packed into 2048-byte packets.
//!
//! A packet starts with a 32-bit header (MSB first): the number of frames
//! that begin in it (6 bits), the number of bits that finish the previous
//! frame before the first new one (15), metadata (3) and how many packets of
//! other streams follow before this stream's next packet (8). Every frame
//! starts with its length in bits (15) and ends with a "more frames" bit.
//!
//! The frame decoder follows FFmpeg's `wmaprodec.c` (LGPL-2.1-or-later, used
//! under GPL-3.0-or-later) restricted to what XMA needs: at most two
//! channels, four subframe sizes (512 down to 128), no LFE channel.

mod tables;

use std::sync::OnceLock;

use tables::*;

pub const PACKET_BYTES: usize = 2048;
const PACKET_BITS: usize = PACKET_BYTES * 8;
const HEADER_BITS: usize = 32;
/// Samples per channel in one frame.
pub const FRAME_SAMPLES: usize = 512;
/// Samples per channel in one subframe, the unit of skips and loop ends.
pub const SUBFRAME_SAMPLES: usize = 128;
const LENGTH_BITS: u32 = 15;
/// 512 >> 2: the smallest subframe.
const MIN_SUBFRAME: usize = SUBFRAME_SAMPLES;
const BLOCK_SIZES: usize = 3;
const MAX_BANDS: usize = 29;
const MAX_SUBFRAMES: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "XMA: {}", self.0)
    }
}

impl std::error::Error for Error {}

// Packets.

/// A packet's header fields.
#[derive(Debug, Clone, Copy)]
pub struct Packet {
    pub frames: u32,
    pub first_frame_bit: u32,
    pub skip: u32,
}

pub fn packet(data: &[u8], index: usize) -> Option<Packet> {
    let start = index.checked_mul(PACKET_BYTES)?;
    let b = data.get(start..)?.get(..4)?;
    let h = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
    Some(Packet {
        frames: h >> 26,
        first_frame_bit: (h >> 11) & 0x7fff,
        skip: h & 0xff,
    })
}

/// One frame's bits gathered out of its packets.
#[derive(Debug, Clone)]
pub struct Frame {
    /// The frame from its length field on, MSB first.
    pub data: Vec<u8>,
    pub bits: usize,
    /// Bit offset in the buffer where it starts, and where the next frame
    /// starts (`None` when the buffer has no further frame).
    pub start: usize,
    pub next: Option<usize>,
}

/// Metadata of a frame read into a caller-supplied buffer by [`read_frame_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameInfo {
    pub bits: usize,
    /// Bit offset in the buffer where it starts, and where the next frame
    /// starts (`None` when the buffer has no further frame).
    pub start: usize,
    pub next: Option<usize>,
}

/// Bit positions in a buffer of packets, skipping each packet's header and
/// the packets of other streams.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn skip_packet_boundary(&mut self) -> Option<()> {
        let previous = self.pos / PACKET_BITS;
        if previous > 0 {
            let skip = packet(self.data, previous - 1)?.skip as usize;
            self.pos = previous.checked_add(skip)?.checked_mul(PACKET_BITS)?;
        }
        self.pos = self.pos.checked_add(HEADER_BITS)?;
        Some(())
    }

    fn bit(&mut self) -> Option<u32> {
        if self.pos.is_multiple_of(PACKET_BITS) {
            // Leaving a packet: jump over the other streams' packets.
            self.skip_packet_boundary()?;
        }
        let byte = *self.data.get(self.pos / 8)?;
        let bit = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Some(bit as u32)
    }

    #[inline(always)]
    fn bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        let in_packet = self.pos % PACKET_BITS;
        if in_packet != 0 && in_packet + (n as usize) <= PACKET_BITS && n <= 24 {
            let byte = self.pos >> 3;
            let shift = (self.pos & 7) as u32;
            let need_bytes = (shift + n).div_ceil(8) as usize;
            let slice = self.data.get(byte..byte + need_bytes)?;
            let mut v = 0u32;
            for &b in slice {
                v = (v << 8) | u32::from(b);
            }
            let extra = need_bytes as u32 * 8 - shift - n;
            self.pos += n as usize;
            return Some((v >> extra) & ((1u32 << n) - 1));
        }
        (0..n).try_fold(0, |v, _| Some(v << 1 | self.bit()?))
    }

    /// Reads a 15-bit frame length field via a 32-bit load when contained
    /// within one packet payload.
    #[inline(always)]
    fn bits15(&mut self) -> Option<usize> {
        let in_packet = self.pos % PACKET_BITS;
        if in_packet != 0 && in_packet + (LENGTH_BITS as usize) <= PACKET_BITS {
            let byte = self.pos >> 3;
            let shift = (self.pos & 7) as u32;
            if let Some(chunk) = self.data.get(byte..byte + 4) {
                let word = u32::from_be_bytes(
                    chunk.try_into().unwrap_or_else(|_| unreachable!()),
                );
                self.pos += LENGTH_BITS as usize;
                return Some(((word << shift) >> (32 - LENGTH_BITS)) as usize);
            }
        }
        self.bits(LENGTH_BITS).map(|v| v as usize)
    }

    /// Copies `count` whole payload bytes into `out`, using whole-slice copies
    /// when byte-aligned and 64-bit word shifts for unaligned runs inside a packet.
    fn read_bytes_into(&mut self, mut count: usize, out: &mut Vec<u8>) -> Option<()> {
        while count > 0 {
            if self.pos.is_multiple_of(PACKET_BITS) {
                self.skip_packet_boundary()?;
            }
            let in_packet = self.pos % PACKET_BITS;
            let avail_bytes = (PACKET_BITS - in_packet) / 8;
            if avail_bytes == 0 {
                out.push(self.bits(8)? as u8);
                count -= 1;
                continue;
            }
            let n = count.min(avail_bytes);
            let byte_pos = self.pos >> 3;
            let shift = (self.pos & 7) as u32;
            if shift == 0 {
                let slice = self.data.get(byte_pos..byte_pos.checked_add(n)?)?;
                out.extend_from_slice(slice);
            } else {
                let src = self.data.get(byte_pos..byte_pos.checked_add(n + 1)?)?;
                let rshift = 8 - shift;
                let base = out.len();
                out.resize(base + n, 0);
                let dst = &mut out[base..];
                let mut i = 0;
                while i + 8 <= n {
                    let cur = u64::from_be_bytes(
                        src[i..i + 8]
                            .try_into()
                            .unwrap_or_else(|_| unreachable!()),
                    );
                    let next = u64::from(src[i + 8]);
                    let shifted = (cur << shift) | (next >> rshift);
                    dst[i..i + 8].copy_from_slice(&shifted.to_be_bytes());
                    i += 8;
                }
                while i < n {
                    dst[i] = (src[i] << shift) | (src[i + 1] >> rshift);
                    i += 1;
                }
            }
            self.pos += n * 8;
            count -= n;
        }
        Some(())
    }

    /// A payload byte, MSB first. At a packet edge the individual bits
    /// may be separated by a header and other streams' packets.
    #[cfg(test)]
    fn byte(&mut self) -> Option<u8> {
        let in_packet = self.pos % PACKET_BITS;
        if in_packet == 0 || in_packet > PACKET_BITS - 8 {
            return self.bits(8).map(|v| v as u8);
        }
        let at = self.pos / 8;
        let shift = self.pos % 8;
        let first = *self.data.get(at)?;
        let byte = if shift == 0 {
            first
        } else {
            (first << shift) | (self.data.get(at + 1)? >> (8 - shift))
        };
        self.pos += 8;
        Some(byte)
    }
}

/// Reads the frame starting at bit `start` (a frame start inside a packet's
/// payload) of `data`, a buffer of whole packets of one stream, into `out`
/// (clearing `out` and reusing its allocation).
pub fn read_frame_into(data: &[u8], start: usize, out: &mut Vec<u8>) -> Option<FrameInfo> {
    out.clear();
    let mut peek = Cursor { data, pos: start };
    let bits = peek.bits15()?;
    if bits <= LENGTH_BITS as usize || bits == 0x7fff {
        return None;
    }
    out.reserve(bits.div_ceil(8));
    let mut cursor = Cursor { data, pos: start };
    if cursor.read_bytes_into(bits / 8, out).is_none() {
        out.clear();
        return None;
    }
    let tail = (bits % 8) as u32;
    if tail != 0 {
        let Some(v) = cursor.bits(tail) else {
            out.clear();
            return None;
        };
        out.push((v << (8 - tail)) as u8);
    }
    let end = cursor.pos;
    let next = next_frame(data, start, end);
    Some(FrameInfo { bits, start, next })
}

/// Reads the frame starting at bit `start` (a frame start inside a packet's
/// payload) of `data`, a buffer of whole packets of one stream.
pub fn read_frame(data: &[u8], start: usize) -> Option<Frame> {
    let mut out = Vec::new();
    let info = read_frame_into(data, start, &mut out)?;
    Some(Frame {
        data: out,
        bits: info.bits,
        start: info.start,
        next: info.next,
    })
}

/// Where the frame after the one at `start`..`end` begins: right after it,
/// unless it was the last frame to begin in its packet and the rest of that
/// packet is padding.
fn next_frame(data: &[u8], start: usize, end: usize) -> Option<usize> {
    let index = start / PACKET_BITS;
    let header = packet(data, index)?;
    let mut at = index * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
    let mut number = 0;
    let pkt_end = (index + 1) * PACKET_BITS;
    while at < start {
        let bits = if at + LENGTH_BITS as usize <= pkt_end {
            let byte = at >> 3;
            let shift = (at & 7) as u32;
            if let Some(chunk) = data.get(byte..byte + 4) {
                let word = u32::from_be_bytes(
                    chunk.try_into().unwrap_or_else(|_| unreachable!()),
                );
                ((word << shift) >> (32 - LENGTH_BITS)) as usize
            } else {
                let mut cursor = Cursor { data, pos: at };
                cursor.bits(LENGTH_BITS)? as usize
            }
        } else {
            let mut cursor = Cursor { data, pos: at };
            cursor.bits(LENGTH_BITS)? as usize
        };
        // The same rule as `read_frame`: a length that does not cover its own
        // field is not a frame. A zero length would never move `at`, so a
        // damaged packet would loop here for good.
        if bits <= LENGTH_BITS as usize {
            return None;
        }
        at += bits;
        number += 1;
    }
    let last = number + 1 >= header.frames;
    let mut end = end;
    // A frame that ends in a packet where no frame begins (the tail of a frame
    // that crossed packets, then padding) is the last one before the next
    // packet that has frames.
    let ends_in_packet_without_frames =
        end / PACKET_BITS != index && !end.is_multiple_of(PACKET_BITS) && packet(data, end / PACKET_BITS)?.frames == 0;
    if end.is_multiple_of(PACKET_BITS) || (last && end / PACKET_BITS == index) || ends_in_packet_without_frames {
        // The next frame begins in the next packet of this stream that has one;
        // a packet with none (a frame spans all of it) holds no start.
        let mut next = (end - 1) / PACKET_BITS + 1 + packet(data, (end - 1) / PACKET_BITS)?.skip as usize;
        let mut header = packet(data, next)?;
        while header.frames == 0 {
            next += 1 + header.skip as usize;
            header = packet(data, next)?;
        }
        end = next * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
    }
    (end / 8 < data.len()).then_some(end)
}

// Bitstream reading inside a frame.

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
}

impl Bits<'_> {
    #[inline(always)]
    fn peek32(&self) -> u32 {
        let byte = self.pos >> 3;
        let bit_off = (self.pos & 7) as u32;
        if let Some(chunk) = self.data.get(byte..byte + 8) {
            let word = u64::from_be_bytes(
                chunk.try_into().unwrap_or_else(|_| unreachable!()),
            );
            return ((word << bit_off) >> 32) as u32;
        }
        self.peek32_tail(byte, bit_off)
    }

    #[cold]
    fn peek32_tail(&self, byte: usize, bit_off: u32) -> u32 {
        let mut v = 0u64;
        for i in 0..5 {
            v = (v << 8) | u64::from(*self.data.get(byte + i).unwrap_or(&0));
        }
        ((v << (24 + bit_off)) >> 32) as u32
    }

    #[inline(always)]
    fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek32() >> (32 - n);
        self.pos += n as usize;
        v
    }

    #[inline(always)]
    fn bit(&mut self) -> bool {
        let byte = self.pos >> 3;
        let v = self
            .data
            .get(byte)
            .is_some_and(|&b| ((b >> (7 - (self.pos & 7))) & 1) != 0);
        self.pos += 1;
        v
    }

    #[inline(always)]
    fn signed(&mut self, n: u32) -> i32 {
        ((self.read(n) << (32 - n)) as i32) >> (32 - n)
    }

    fn consumed(&self) -> usize {
        self.pos
    }

    fn overread(&self) -> bool {
        self.pos > self.end
    }
}

const VLC_FAST_BITS: u32 = 10;
const VLC_FAST_SIZE: usize = 1 << VLC_FAST_BITS;

/// A prefix code built like FFmpeg's `ff_vlc_init_from_lengths`: codes are
/// handed out in table order, each the next free one of its length.
struct Vlc {
    /// Direct lookup for codes up to [`VLC_FAST_BITS`] bits: `(symbol, len)`,
    /// with `len == 0` marking longer codes that fall back to `codes`.
    fast: Box<[(i16, u8); VLC_FAST_SIZE]>,
    /// Left-aligned code, length, symbol; sorted by code.
    codes: Vec<(u32, u8, i32)>,
}

impl Vlc {
    fn new(entries: impl Iterator<Item = (i32, u8)>) -> Vlc {
        let mut code = 0u64;
        let mut codes = Vec::new();
        let mut fast = Box::new([(0i16, 0u8); VLC_FAST_SIZE]);
        for (symbol, len) in entries {
            let left = code as u32;
            codes.push((left, len, symbol));
            if (1..=VLC_FAST_BITS as u8).contains(&len)
                && let Ok(sym16) = i16::try_from(symbol)
            {
                let start = (left >> (32 - VLC_FAST_BITS)) as usize;
                let count = 1usize << (VLC_FAST_BITS - u32::from(len));
                fast[start..start + count].fill((sym16, len));
            }
            code += 1 << (32 - len);
        }
        Vlc { fast, codes }
    }

    #[inline(always)]
    fn read(&self, bits: &mut Bits) -> i32 {
        let v = bits.peek32();
        let (sym, len) = self.fast[(v >> (32 - VLC_FAST_BITS)) as usize];
        if len != 0 {
            bits.pos += usize::from(len);
            return i32::from(sym);
        }
        self.read_slow(bits, v)
    }

    /// Reads one VLC symbol and, on a fast-table hit, returns `(symbol, rest, avail)`
    /// where `rest` holds the immediately following `avail` bits (`>= 22`) left-aligned
    /// so callers can consume trailing sign bits without reloading the bitstream.
    #[inline(always)]
    fn read_fast_peek(&self, bits: &mut Bits) -> (i32, u32, u32) {
        let v = bits.peek32();
        let (sym, len) = self.fast[(v >> (32 - VLC_FAST_BITS)) as usize];
        if len != 0 {
            let l = u32::from(len);
            bits.pos += l as usize;
            return (i32::from(sym), v << l, 32 - l);
        }
        (self.read_slow(bits, v), 0, 0)
    }

    #[cold]
    fn read_slow(&self, bits: &mut Bits, v: u32) -> i32 {
        let i = self.codes.partition_point(|c| c.0 <= v) - 1;
        let (_, len, symbol) = self.codes[i];
        bits.pos += usize::from(len);
        symbol
    }
}

struct Codes {
    scale: Vlc,
    scale_rl: Vlc,
    coef: [Vlc; 2],
    vec4: Vlc,
    vec2: Vlc,
    vec1: Vlc,
}

fn codes() -> &'static Codes {
    static CODES: OnceLock<Codes> = OnceLock::new();
    CODES.get_or_init(|| {
        let pairs = |t: &'static [(u16, u8)], offset: i32| {
            Vlc::new(t.iter().map(move |&(s, l)| (s as i32 + offset, l)))
        };
        Codes {
            scale: pairs(&SCALE, -60),
            scale_rl: pairs(&SCALE_RL, 0),
            coef: [
                Vlc::new(COEF0_SYMS.iter().zip(COEF0_LENS).map(|(&s, l)| (s as i32, l))),
                pairs(&COEF1, 0),
            ],
            vec4: Vlc::new(VEC4_SYMS.iter().zip(VEC4_LENS).map(|(&s, l)| (s as i32 - 1, l))),
            vec2: pairs(&VEC2, -1),
            vec1: pairs(&VEC1, 0),
        }
    })
}

/// `ff_wma_get_large_val`.
fn large_value(bits: &mut Bits) -> u32 {
    let mut n = 8;
    if bits.bit() {
        n += 8;
        if bits.bit() {
            n += 8;
            if bits.bit() {
                n += 7;
            }
        }
    }
    bits.read(n)
}

fn log2(v: usize) -> u32 {
    usize::BITS - 1 - v.max(1).leading_zeros()
}

// The inverse transform.

/// Half-length inverse MDCT as FFmpeg defines it (`av_tx` MDCT, inverse):
/// `n` coefficients to the middle `n` samples of the 2n-sample window,
/// negated and scaled by `scale`. Computed as a DCT-IV through an
/// n/2-point complex FFT.
///
/// The rotations come from [`Rotations`], built once per subframe size, so
/// a subframe costs no sines or cosines and no allocation.
fn imdct_half(input: &[f32], out: &mut [f32], scale: f32) {
    let n = input.len();
    let m = n / 2;
    if m == 0 {
        return;
    }
    let built;
    let rotations = match rotations().get(log2(n).wrapping_sub(7) as usize) {
        Some(r) if r.pre_re.len() == m => r,
        _ => {
            built = Rotations::new(n);
            &built
        }
    };
    let mut stack = [std::mem::MaybeUninit::<f64>::uninit(); FRAME_SAMPLES];
    let mut heap = Vec::new();
    assert_eq!(rotations.reversed.len(), m);
    // Pre-rotation, writing sequentially in bit-reversed order (since bit-reversal
    // is an involution, `reversed[i] = k` iff `reversed[k] = i`), which eliminates
    // zero-initializing the stack buffer and avoids scattered writes.
    let (re, im): (&mut [f64], &mut [f64]) = if m <= FRAME_SAMPLES / 2 {
        let (re_u, im_u) = stack[..2 * m].split_at_mut(m);
        for (i, &k_u16) in rotations.reversed.iter().enumerate() {
            let k = k_u16 as usize;
            let (a, b) = (input[2 * k] as f64, input[n - 1 - 2 * k] as f64);
            let (c, s) = (rotations.pre_re[k], rotations.pre_im[k]);
            re_u[i].write(a * c - b * s);
            im_u[i].write(a * s + b * c);
        }
        // SAFETY: `rotations.reversed.len() == m`, so every element of `re_u[..m]`
        // and `im_u[..m]` was initialized above.
        unsafe {
            (
                std::slice::from_raw_parts_mut(re_u.as_mut_ptr().cast::<f64>(), m),
                std::slice::from_raw_parts_mut(im_u.as_mut_ptr().cast::<f64>(), m),
            )
        }
    } else {
        heap.resize(2 * m, 0f64);
        let (re, im) = heap.split_at_mut(m);
        for (i, &k_u16) in rotations.reversed.iter().enumerate() {
            let k = k_u16 as usize;
            let (a, b) = (input[2 * k] as f64, input[n - 1 - 2 * k] as f64);
            let (c, s) = (rotations.pre_re[k], rotations.pre_im[k]);
            re[i] = a * c - b * s;
            im[i] = a * s + b * c;
        }
        (re, im)
    };
    #[cfg(target_arch = "x86_64")]
    if m >= 8
        && m.is_multiple_of(8)
        && out.len() >= n
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: AVX2 support verified; `re`, `im`, `post_re`, `post_im` each
        // have length `m`, `twiddle_re`/`twiddle_im` have length `m - 1`, and
        // `out` has length `>= 2 * m`.
        unsafe {
            butterflies_avx2_all_stages(&rotations.twiddle_re, &rotations.twiddle_im, re, im);
            post_rotate_avx2(re, im, &rotations.post_re, &rotations.post_im, out, scale);
        }
        return;
    }
    rotations.butterflies(re, im);
    let post = rotations.post_re.iter().zip(&rotations.post_im);
    for (k, ((&re, &im), (&c, &s))) in re.iter().zip(im.iter()).zip(post).enumerate() {
        let (wr, wi) = (re * c - im * s, re * s + im * c);
        // DCT-IV: c[2k] = Re, c[n-1-2k] = -Im; output j is c[n-1-j].
        out[n - 1 - 2 * k] = (wr as f32) * scale;
        out[2 * k] = -(wi as f32) * scale;
    }
}

/// Everything [`imdct_half`] needs for one size `n` that does not depend on
/// the coefficients: the pre-rotation `exp(-iπk/n)` and post-rotation
/// `exp(-iπ(4k+1)/4n)` of each of the n/2 FFT points, the FFT's bit-reversed
/// order and its butterfly rotations. Each value is computed with the same
/// expression (for the butterflies the same running product) the transform
/// used to work out on every call, so it gives the same bits.
struct Rotations {
    pre_re: Vec<f64>,
    pre_im: Vec<f64>,
    post_re: Vec<f64>,
    post_im: Vec<f64>,
    /// Where the bit-reversal permutation puts each point.
    reversed: Vec<u16>,
    /// The butterfly rotations of every stage, the stage of length `len`
    /// starting at `len / 2 - 1`.
    twiddle_re: Vec<f64>,
    twiddle_im: Vec<f64>,
}

impl Rotations {
    fn new(n: usize) -> Rotations {
        let m = n / 2;
        let (pre_re, pre_im) = (0..m)
            .map(|k| {
                let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
                (c, s)
            })
            .unzip();
        let (post_re, post_im) = (0..m)
            .map(|k| {
                let (s, c) =
                    (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
                (c, s)
            })
            .unzip();
        // The swaps of the in-place bit-reversal, applied to the identity.
        let mut reversed: Vec<u16> = (0..m as u16).collect();
        let mut j = 0;
        for i in 1..m {
            let mut bit = m >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                reversed.swap(i, j);
            }
        }
        let mut twiddle_re = Vec::with_capacity(m.saturating_sub(1));
        let mut twiddle_im = Vec::with_capacity(m.saturating_sub(1));
        let mut len = 2;
        while len <= m {
            let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
            let (mut cr, mut ci) = (1.0, 0.0);
            for _ in 0..len / 2 {
                twiddle_re.push(cr);
                twiddle_im.push(ci);
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
            len <<= 1;
        }
        Rotations {
            pre_re,
            pre_im,
            post_re,
            post_im,
            reversed,
            twiddle_re,
            twiddle_im,
        }
    }

    /// The butterfly stages of an in-place radix-2 forward DFT
    /// (`exp(-2πi nk/N)`) on points already in bit-reversed order.
    fn butterflies(&self, re: &mut [f64], im: &mut [f64]) {
        let m = re.len().min(im.len());
        #[cfg(target_arch = "x86_64")]
        if m >= 8 && m.is_multiple_of(8) && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support was verified at runtime by `is_x86_feature_detected!`.
            unsafe {
                butterflies_avx2_all_stages(&self.twiddle_re, &self.twiddle_im, re, im);
            }
            return;
        }
        let mut len = 2;
        while len <= m {
            let half = len / 2;
            let wr = &self.twiddle_re[half - 1..][..half];
            let wi = &self.twiddle_im[half - 1..][..half];
            let blocks = re[..m]
                .chunks_exact_mut(len)
                .zip(im[..m].chunks_exact_mut(len));
            for (re, im) in blocks {
                let (are, bre) = re.split_at_mut(half);
                let (aim, bim) = im.split_at_mut(half);
                butterfly_block_scalar(are, aim, bre, bim, wr, wi);
            }
            len <<= 1;
        }
    }
}

/// One block of butterflies (scalar): `a + w·b` into `a`, `a − w·b` into `b`.
#[inline(always)]
fn butterfly_block_scalar(
    are: &mut [f64],
    aim: &mut [f64],
    bre: &mut [f64],
    bim: &mut [f64],
    wr: &[f64],
    wi: &[f64],
) {
    let lanes = are
        .iter_mut()
        .zip(aim)
        .zip(bre.iter_mut().zip(bim))
        .zip(wr.iter().zip(wi));
    for (((ar, ai), (br, bi)), (&cr, &ci)) in lanes {
        let (tr, ti) = (*br * cr - *bi * ci, *br * ci + *bi * cr);
        (*br, *bi) = (*ar - tr, *ai - ti);
        (*ar, *ai) = (*ar + tr, *ai + ti);
    }
}

/// One block of butterflies using 256-bit AVX2 `f64` vectors with separate
/// mul/add/sub (never FMA) so every result matches scalar IEEE-754 bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn butterfly_block_avx2(
    are: &mut [f64],
    aim: &mut [f64],
    bre: &mut [f64],
    bim: &mut [f64],
    wr: &[f64],
    wi: &[f64],
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };

    let n = are
        .len()
        .min(aim.len())
        .min(bre.len())
        .min(bim.len())
        .min(wr.len())
        .min(wi.len());
    let mut i = 0;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`, so all six slices hold at least 4 `f64` values
        // at offset `i`, and mutable slices come from disjoint halves/buffers.
        // AVX2 is enabled via `#[target_feature(enable = "avx2")]`.
        unsafe {
            let ar = _mm256_loadu_pd(are.as_ptr().add(i));
            let ai = _mm256_loadu_pd(aim.as_ptr().add(i));
            let br = _mm256_loadu_pd(bre.as_ptr().add(i));
            let bi = _mm256_loadu_pd(bim.as_ptr().add(i));
            let cr = _mm256_loadu_pd(wr.as_ptr().add(i));
            let ci = _mm256_loadu_pd(wi.as_ptr().add(i));

            let tr = _mm256_sub_pd(_mm256_mul_pd(br, cr), _mm256_mul_pd(bi, ci));
            let ti = _mm256_add_pd(_mm256_mul_pd(br, ci), _mm256_mul_pd(bi, cr));

            _mm256_storeu_pd(bre.as_mut_ptr().add(i), _mm256_sub_pd(ar, tr));
            _mm256_storeu_pd(bim.as_mut_ptr().add(i), _mm256_sub_pd(ai, ti));
            _mm256_storeu_pd(are.as_mut_ptr().add(i), _mm256_add_pd(ar, tr));
            _mm256_storeu_pd(aim.as_mut_ptr().add(i), _mm256_add_pd(ai, ti));
        }
        i += 4;
    }
    if i < n {
        butterfly_block_scalar(
            &mut are[i..n],
            &mut aim[i..n],
            &mut bre[i..n],
            &mut bim[i..n],
            &wr[i..n],
            &wi[i..n],
        );
    }
}

/// Runs all butterfly stages (`len = 2, 4, 8..=m`) inside one AVX2 region using
/// separate mul/add/sub (never FMA) so every result matches scalar IEEE-754 bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn butterflies_avx2_all_stages(
    twiddle_re: &[f64],
    twiddle_im: &[f64],
    re: &mut [f64],
    im: &mut [f64],
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_permute2f128_pd, _mm256_set_pd,
        _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd, _mm256_unpackhi_pd, _mm256_unpacklo_pd,
    };

    let m = re.len().min(im.len());
    debug_assert!(
        m >= 8
            && m.is_multiple_of(8)
            && twiddle_re.len() + 1 >= m
            && twiddle_im.len() + 1 >= m
    );

    // Stage len = 2 (half = 1): 4 butterflies (8 f64s) per iteration.
    {
        let cr = _mm256_set1_pd(twiddle_re[0]);
        let ci = _mm256_set1_pd(twiddle_im[0]);
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let mut i = 0;
        while i + 8 <= m {
            // SAFETY: `i + 8 <= m`, so `rp[i..i+8]` and `ip[i..i+8]` are in bounds and disjoint.
            unsafe {
                let r0 = _mm256_loadu_pd(rp.add(i));
                let r1 = _mm256_loadu_pd(rp.add(i + 4));
                let m0 = _mm256_loadu_pd(ip.add(i));
                let m1 = _mm256_loadu_pd(ip.add(i + 4));

                let ar = _mm256_unpacklo_pd(r0, r1);
                let br = _mm256_unpackhi_pd(r0, r1);
                let ai = _mm256_unpacklo_pd(m0, m1);
                let bi = _mm256_unpackhi_pd(m0, m1);

                let tr = _mm256_sub_pd(_mm256_mul_pd(br, cr), _mm256_mul_pd(bi, ci));
                let ti = _mm256_add_pd(_mm256_mul_pd(br, ci), _mm256_mul_pd(bi, cr));

                let out_ar = _mm256_add_pd(ar, tr);
                let out_br = _mm256_sub_pd(ar, tr);
                let out_ai = _mm256_add_pd(ai, ti);
                let out_bi = _mm256_sub_pd(ai, ti);

                _mm256_storeu_pd(rp.add(i), _mm256_unpacklo_pd(out_ar, out_br));
                _mm256_storeu_pd(rp.add(i + 4), _mm256_unpackhi_pd(out_ar, out_br));
                _mm256_storeu_pd(ip.add(i), _mm256_unpacklo_pd(out_ai, out_bi));
                _mm256_storeu_pd(ip.add(i + 4), _mm256_unpackhi_pd(out_ai, out_bi));
            }
            i += 8;
        }
    }

    // Stage len = 4 (half = 2): 2 blocks (4 butterflies, 8 f64s) per iteration.
    {
        let cr = _mm256_set_pd(twiddle_re[2], twiddle_re[1], twiddle_re[2], twiddle_re[1]);
        let ci = _mm256_set_pd(twiddle_im[2], twiddle_im[1], twiddle_im[2], twiddle_im[1]);
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let mut i = 0;
        while i + 8 <= m {
            // SAFETY: `i + 8 <= m`, so `rp[i..i+8]` and `ip[i..i+8]` are in bounds and disjoint.
            unsafe {
                let r0 = _mm256_loadu_pd(rp.add(i));
                let r1 = _mm256_loadu_pd(rp.add(i + 4));
                let m0 = _mm256_loadu_pd(ip.add(i));
                let m1 = _mm256_loadu_pd(ip.add(i + 4));

                let ar = _mm256_permute2f128_pd::<0x20>(r0, r1);
                let br = _mm256_permute2f128_pd::<0x31>(r0, r1);
                let ai = _mm256_permute2f128_pd::<0x20>(m0, m1);
                let bi = _mm256_permute2f128_pd::<0x31>(m0, m1);

                let tr = _mm256_sub_pd(_mm256_mul_pd(br, cr), _mm256_mul_pd(bi, ci));
                let ti = _mm256_add_pd(_mm256_mul_pd(br, ci), _mm256_mul_pd(bi, cr));

                let out_ar = _mm256_add_pd(ar, tr);
                let out_br = _mm256_sub_pd(ar, tr);
                let out_ai = _mm256_add_pd(ai, ti);
                let out_bi = _mm256_sub_pd(ai, ti);

                _mm256_storeu_pd(rp.add(i), _mm256_permute2f128_pd::<0x20>(out_ar, out_br));
                _mm256_storeu_pd(rp.add(i + 4), _mm256_permute2f128_pd::<0x31>(out_ar, out_br));
                _mm256_storeu_pd(ip.add(i), _mm256_permute2f128_pd::<0x20>(out_ai, out_bi));
                _mm256_storeu_pd(ip.add(i + 4), _mm256_permute2f128_pd::<0x31>(out_ai, out_bi));
            }
            i += 8;
        }
    }

    // Stages len = 8..=m (half >= 4).
    let mut len = 8;
    while len <= m {
        let half = len / 2;
        let wr = &twiddle_re[half - 1..][..half];
        let wi = &twiddle_im[half - 1..][..half];
        let blocks = re[..m]
            .chunks_exact_mut(len)
            .zip(im[..m].chunks_exact_mut(len));
        for (re, im) in blocks {
            let (are, bre) = re.split_at_mut(half);
            let (aim, bim) = im.split_at_mut(half);
            // SAFETY: AVX2 is guaranteed by `#[target_feature(enable = "avx2")]`.
            unsafe {
                butterfly_block_avx2(are, aim, bre, bim, wr, wi);
            }
        }
        len <<= 1;
    }
}

/// Post-rotation and DCT-IV interleave using 256-bit AVX2 `f64` vectors with
/// separate mul/add/sub (never FMA) so every `f32` matches scalar IEEE-754 bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn post_rotate_avx2(
    re: &[f64],
    im: &[f64],
    post_re: &[f64],
    post_im: &[f64],
    out: &mut [f32],
    scale: f32,
) {
    use std::arch::x86_64::{
        _mm_mul_ps, _mm_set1_ps, _mm_shuffle_ps, _mm_storeu_ps, _mm_unpackhi_ps, _mm_unpacklo_ps,
        _mm_xor_ps, _mm256_add_pd, _mm256_cvtpd_ps, _mm256_loadu_pd, _mm256_mul_pd, _mm256_sub_pd,
    };

    let m = re.len();
    let n = 2 * m;
    debug_assert!(
        m >= 8
            && m.is_multiple_of(8)
            && im.len() >= m
            && post_re.len() >= m
            && post_im.len() >= m
            && out.len() >= n
    );
    let vscale = _mm_set1_ps(scale);
    let neg_zero = _mm_set1_ps(-0.0f32);
    let rp = re.as_ptr();
    let ip = im.as_ptr();
    let cp = post_re.as_ptr();
    let sp = post_im.as_ptr();
    let op = out.as_mut_ptr();

    let half_m = m / 2;
    let mut k = 0;
    while k < half_m {
        let km = m - 4 - k;
        // SAFETY: `k + 4 <= half_m <= km` and `km + 4 <= m`; `f_off + 8 <= b_off`
        // and `b_off + 8 <= n`, so all loads/stores are in bounds and disjoint.
        unsafe {
            let re_f = _mm256_loadu_pd(rp.add(k));
            let im_f = _mm256_loadu_pd(ip.add(k));
            let c_f = _mm256_loadu_pd(cp.add(k));
            let s_f = _mm256_loadu_pd(sp.add(k));
            let wr_f = _mm_mul_ps(
                _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_mul_pd(re_f, c_f), _mm256_mul_pd(im_f, s_f))),
                vscale,
            );
            let wi_f = _mm_mul_ps(
                _mm_xor_ps(
                    _mm256_cvtpd_ps(_mm256_add_pd(_mm256_mul_pd(re_f, s_f), _mm256_mul_pd(im_f, c_f))),
                    neg_zero,
                ),
                vscale,
            );

            let re_b = _mm256_loadu_pd(rp.add(km));
            let im_b = _mm256_loadu_pd(ip.add(km));
            let c_b = _mm256_loadu_pd(cp.add(km));
            let s_b = _mm256_loadu_pd(sp.add(km));
            let wr_b = _mm_mul_ps(
                _mm256_cvtpd_ps(_mm256_sub_pd(_mm256_mul_pd(re_b, c_b), _mm256_mul_pd(im_b, s_b))),
                vscale,
            );
            let wi_b = _mm_mul_ps(
                _mm_xor_ps(
                    _mm256_cvtpd_ps(_mm256_add_pd(_mm256_mul_pd(re_b, s_b), _mm256_mul_pd(im_b, c_b))),
                    neg_zero,
                ),
                vscale,
            );

            let wr_b_rev = _mm_shuffle_ps::<0x1B>(wr_b, wr_b);
            let wr_f_rev = _mm_shuffle_ps::<0x1B>(wr_f, wr_f);

            let f_off = 2 * k;
            let b_off = n - 8 - f_off;
            _mm_storeu_ps(op.add(f_off), _mm_unpacklo_ps(wi_f, wr_b_rev));
            _mm_storeu_ps(op.add(f_off + 4), _mm_unpackhi_ps(wi_f, wr_b_rev));
            _mm_storeu_ps(op.add(b_off), _mm_unpacklo_ps(wi_b, wr_f_rev));
            _mm_storeu_ps(op.add(b_off + 4), _mm_unpackhi_ps(wi_b, wr_f_rev));
        }
        k += 4;
    }
}

/// [`Rotations`] for subframes of 128, 256 and 512 samples.
fn rotations() -> &'static [Rotations; 3] {
    static ROTATIONS: OnceLock<[Rotations; 3]> = OnceLock::new();
    ROTATIONS.get_or_init(|| {
        [
            Rotations::new(128),
            Rotations::new(256),
            Rotations::new(512),
        ]
    })
}

/// `ff_sine_windows`: the rising half of a sine window of length `n`.
fn sine_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin() as f32)
        .collect()
}

// The frame decoder.

#[derive(Clone)]
struct Channel {
    prev_block_len: usize,
    transmit_coefs: bool,
    num_subframes: usize,
    subframe_len: [usize; MAX_SUBFRAMES],
    cur_subframe: usize,
    decoded_samples: usize,
    quant_step: i32,
    reuse_sf: bool,
    scale_factor_step: i32,
    max_scale_factor: i32,
    saved_scale_factors: [[i32; MAX_BANDS]; 2],
    scale_factor_idx: usize,
    /// Which of the two saved sets is in use for this subframe.
    scale_factors: usize,
    table_idx: usize,
    num_vec_coeffs: usize,
    coeffs: [f32; FRAME_SAMPLES],
    /// The frame's output, then half a frame of overlap for the next one.
    out: [f32; FRAME_SAMPLES + FRAME_SAMPLES / 2],
}

impl Channel {
    fn new() -> Self {
        Channel {
            prev_block_len: FRAME_SAMPLES,
            transmit_coefs: false,
            num_subframes: 0,
            subframe_len: [0; MAX_SUBFRAMES],
            cur_subframe: 0,
            decoded_samples: 0,
            quant_step: 0,
            reuse_sf: false,
            scale_factor_step: 1,
            max_scale_factor: 0,
            saved_scale_factors: [[0; MAX_BANDS]; 2],
            scale_factor_idx: 0,
            scale_factors: 0,
            table_idx: 0,
            num_vec_coeffs: 0,
            coeffs: [0.0; FRAME_SAMPLES],
            out: [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2],
        }
    }
}

/// Decodes the frames of one mono or stereo stream.
#[derive(Clone)]
pub struct Decoder {
    channels: usize,
    num_sfb: [usize; BLOCK_SIZES],
    sfb_offsets: [[usize; MAX_BANDS + 1]; BLOCK_SIZES],
    sf_offsets: [[[usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES],
    ch: [Channel; 2],
    // Per subframe.
    subframe_len: usize,
    channels_for_cur_subframe: usize,
    channel_indexes: [usize; 2],
    num_bands: usize,
    table_idx: usize,
    esc_len: u32,
    transmit_num_vec_coeffs: bool,
    transform: bool,
    transform_band: [bool; MAX_BANDS],
    parsed_all_subframes: bool,
}

/// What the decoder needs from the stream format: the channel count and
/// the sample rate, which sets the scale factor band layout.
impl Decoder {
    pub fn new(channels: usize, sample_rate: u32) -> Decoder {
        let channels = channels.clamp(1, 2);
        let rate = match sample_rate {
            r if r > 44_100 => 48_000,
            r if r > 32_000 => 44_100,
            r if r > 24_000 => 32_000,
            _ => 24_000,
        };
        let mut sfb_offsets = [[0usize; MAX_BANDS + 1]; BLOCK_SIZES];
        let mut num_sfb = [0usize; BLOCK_SIZES];
        for i in 0..BLOCK_SIZES {
            let subframe_len = FRAME_SAMPLES >> i;
            let offsets = &mut sfb_offsets[i];
            let mut band = 1;
            for &freq in CRITICAL_FREQ.iter().take(MAX_BANDS - 1) {
                if offsets[band - 1] >= subframe_len {
                    break;
                }
                let offset = ((subframe_len * 2 * freq as usize) / rate + 2) & !3;
                if offset > offsets[band - 1] {
                    offsets[band] = offset;
                    band += 1;
                }
                if offset >= subframe_len {
                    break;
                }
            }
            offsets[band - 1] = subframe_len;
            num_sfb[i] = band - 1;
        }
        let mut sf_offsets = [[[0usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES];
        for i in 0..BLOCK_SIZES {
            for b in 0..num_sfb[i] {
                let offset = ((sfb_offsets[i][b] + sfb_offsets[i][b + 1] - 1) << i) >> 1;
                for x in 0..BLOCK_SIZES {
                    let mut v = 0;
                    while v + 1 < MAX_BANDS && (sfb_offsets[x][v + 1] << x) < offset {
                        v += 1;
                    }
                    sf_offsets[i][x][b] = v;
                }
            }
        }
        Decoder {
            channels,
            num_sfb,
            sfb_offsets,
            sf_offsets,
            ch: [Channel::new(), Channel::new()],
            subframe_len: FRAME_SAMPLES,
            channels_for_cur_subframe: 0,
            channel_indexes: [0, 1],
            num_bands: 0,
            table_idx: 0,
            esc_len: 0,
            transmit_num_vec_coeffs: false,
            transform: false,
            transform_band: [false; MAX_BANDS],
            parsed_all_subframes: false,
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Forgets the overlap with earlier frames (a new stream or a seek).
    pub fn reset(&mut self) {
        self.ch = [Channel::new(), Channel::new()];
    }

    /// Decodes one frame (`frame.data`, `frame.bits`) and appends
    /// `FRAME_SAMPLES` interleaved samples per channel to `out`.
    pub fn decode(&mut self, data: &[u8], bits: usize, out: &mut Vec<i16>) -> Result<(), Error> {
        let mut b = Bits {
            data,
            pos: 0,
            // Past the data there are only zeros to read. A count beyond it
            // would never let a stereo tile header overread, and its loop
            // takes no subframe on zero bits, so it would spin for good.
            end: bits.min(data.len().saturating_mul(8)),
        };
        let len = b.read(LENGTH_BITS) as usize;
        let result = self.frame(&mut b, len);
        if result.is_err() {
            // Whatever the frame held is lost; keep the stream's timing.
            for c in 0..self.channels {
                self.ch[c].out = [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2];
            }
        }
        if self.channels == 1 {
            append_pcm_mono(&self.ch[0].out[..FRAME_SAMPLES], out);
        } else {
            append_pcm_stereo(
                &self.ch[0].out[..FRAME_SAMPLES],
                &self.ch[1].out[..FRAME_SAMPLES],
                out,
            );
        }
        for c in 0..self.channels {
            self.ch[c].out.copy_within(FRAME_SAMPLES.., 0);
        }
        result
    }

    /// The overlap left after the last frame, then silence: half a frame of
    /// samples per channel.
    pub fn flush(&mut self, out: &mut Vec<i16>) {
        if self.channels == 1 {
            append_pcm_mono(&self.ch[0].out[..FRAME_SAMPLES / 2], out);
        } else {
            append_pcm_stereo(
                &self.ch[0].out[..FRAME_SAMPLES / 2],
                &self.ch[1].out[..FRAME_SAMPLES / 2],
                out,
            );
        }
        self.reset();
    }

    fn frame(&mut self, b: &mut Bits, len: usize) -> Result<(), Error> {
        self.tile_header(b)?;
        // Post-processing transform.
        if self.channels > 1 && b.bit() && b.bit() {
            b.read((self.channels * self.channels * 4) as u32);
        }
        // Dynamic range compression gain, unused.
        b.read(8);
        if b.bit() {
            // Trim at start and end, which only WMA Pro files apply.
            if b.bit() {
                b.read(log2(FRAME_SAMPLES * 2));
            }
            if b.bit() {
                b.read(log2(FRAME_SAMPLES * 2));
            }
        }
        self.parsed_all_subframes = false;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            ch.decoded_samples = 0;
            ch.cur_subframe = 0;
            ch.reuse_sf = false;
        }
        while !self.parsed_all_subframes {
            self.subframe(b)?;
        }
        // FFmpeg flags `len != consumed + 2` but keeps the samples; so do we.
        if b.overread() || b.consumed() > len {
            return Err(Error("frame overread"));
        }
        Ok(())
    }

    fn subframe_length(&self, b: &mut Bits, offset: usize) -> Result<usize, Error> {
        if offset == FRAME_SAMPLES - MIN_SUBFRAME {
            return Ok(MIN_SUBFRAME);
        }
        // Four subframe sizes: a 1-bit "not maximal", then 1 bit of shift.
        let shift = if b.bit() { 1 + b.read(1) } else { 0 };
        let len = FRAME_SAMPLES >> shift;
        if len < MIN_SUBFRAME {
            return Err(Error("subframe length"));
        }
        Ok(len)
    }

    fn tile_header(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut num_samples = [0usize; 2];
        let mut contains = [false; 2];
        let mut channels_for_cur_subframe = self.channels;
        let mut min_channel_len = 0;
        for c in 0..self.channels {
            self.ch[c].num_subframes = 0;
        }
        let fixed = b.bit();
        loop {
            for c in 0..self.channels {
                contains[c] = num_samples[c] == min_channel_len
                    && (fixed
                        || channels_for_cur_subframe == 1
                        || min_channel_len == FRAME_SAMPLES - MIN_SUBFRAME
                        || b.bit());
            }
            let subframe_len = self.subframe_length(b, min_channel_len)?;
            min_channel_len += subframe_len;
            for c in 0..self.channels {
                let ch = &mut self.ch[c];
                if contains[c] {
                    if ch.num_subframes >= MAX_SUBFRAMES {
                        return Err(Error("too many subframes"));
                    }
                    ch.subframe_len[ch.num_subframes] = subframe_len;
                    num_samples[c] += subframe_len;
                    ch.num_subframes += 1;
                    if num_samples[c] > FRAME_SAMPLES {
                        return Err(Error("channel longer than a frame"));
                    }
                } else if num_samples[c] <= min_channel_len {
                    if num_samples[c] < min_channel_len {
                        channels_for_cur_subframe = 0;
                        min_channel_len = num_samples[c];
                    }
                    channels_for_cur_subframe += 1;
                }
            }
            if min_channel_len >= FRAME_SAMPLES || b.overread() {
                break;
            }
        }
        if b.overread() {
            return Err(Error("tile header"));
        }
        Ok(())
    }

    fn channel_transform(&mut self, b: &mut Bits) -> Result<(), Error> {
        self.transform = false;
        if self.channels == 1 {
            return Ok(());
        }
        if b.bit() {
            return Err(Error("channel transform bit"));
        }
        // One group holding every channel of the subframe.
        if self.channels_for_cur_subframe == 2 {
            if b.bit() {
                if b.bit() {
                    return Err(Error("channel transform type"));
                }
            } else {
                self.transform = true;
            }
        }
        if self.transform {
            if !b.bit() {
                for i in 0..self.num_bands {
                    self.transform_band[i] = b.bit();
                }
            } else {
                self.transform_band = [true; MAX_BANDS];
            }
        }
        Ok(())
    }

    fn coefficients(&mut self, b: &mut Bits, c: usize) -> Result<(), Error> {
        let codes = codes();
        let table = b.bit() as usize;
        let (run, level): (&[u16], &[f32]) = if table == 1 {
            (&COEF1_RUN, &COEF1_LEVEL)
        } else {
            (&COEF0_RUN, &COEF0_LEVEL)
        };
        let subframe_len = self.subframe_len;
        let ch = &mut self.ch[c];
        let mut rl_mode = false;
        let mut cur = 0;
        let mut num_zeros = 0;
        while (self.transmit_num_vec_coeffs || !rl_mode) && cur + 3 < ch.num_vec_coeffs {
            let mut vals = [0u32; 4];
            let (idx, mut rest, mut avail) = codes.vec4.read_fast_peek(b);
            if idx < 0 {
                avail = 0;
                for i in (0..4).step_by(2) {
                    let idx = codes.vec2.read(b);
                    if idx < 0 {
                        for v in &mut vals[i..i + 2] {
                            let mut x = codes.vec1.read(b) as u32;
                            if x as usize == VEC1.len() - 1 {
                                x += large_value(b);
                            }
                            *v = x;
                        }
                    } else {
                        vals[i] = (idx >> 4) as u32;
                        vals[i + 1] = (idx & 0xf) as u32;
                    }
                }
            } else {
                vals = [
                    (idx >> 12) as u32,
                    ((idx >> 8) & 0xf) as u32,
                    ((idx >> 4) & 0xf) as u32,
                    (idx & 0xf) as u32,
                ];
            }
            for v in vals {
                if v != 0 {
                    let negative = if avail > 0 {
                        let neg = (rest as i32) >= 0;
                        rest <<= 1;
                        avail -= 1;
                        b.pos += 1;
                        neg
                    } else {
                        !b.bit()
                    };
                    ch.coeffs[cur] = if negative { -(v as f32) } else { v as f32 };
                    num_zeros = 0;
                } else {
                    ch.coeffs[cur] = 0.0;
                    num_zeros += 1;
                    rl_mode |= num_zeros > subframe_len >> 8;
                }
                cur += 1;
            }
            if b.overread() {
                return Err(Error("vector coefficients"));
            }
        }
        if cur < subframe_len {
            ch.coeffs[cur..subframe_len].fill(0.0);
            // `ff_wma_run_level_decode`, version 1.
            let mask = subframe_len - 1;
            let mut offset = cur;
            while offset < subframe_len {
                let (code, rest, avail) = codes.coef[table].read_fast_peek(b);
                if code > 1 {
                    offset += run[code as usize] as usize;
                    let negative = if avail > 0 {
                        b.pos += 1;
                        (rest as i32) >= 0
                    } else {
                        !b.bit()
                    };
                    let v = level[code as usize];
                    ch.coeffs[offset & mask] = if negative { -v } else { v };
                } else if code == 1 {
                    break;
                } else {
                    let value = large_value(b) as i32;
                    if b.bit() {
                        if b.bit() {
                            if b.bit() {
                                // A broken escape ends the channel's
                                // coefficients, as in FFmpeg.
                                break;
                            }
                            offset += b.read(self.esc_len) as usize + 4;
                        } else {
                            offset += b.read(2) as usize + 1;
                        }
                    }
                    let negative = !b.bit();
                    ch.coeffs[offset & mask] = if negative { -value } else { value } as f32;
                }
                if b.overread() {
                    return Err(Error("run level coefficients"));
                }
                offset += 1;
            }
        }
        Ok(())
    }

    fn scale_factors(&mut self, b: &mut Bits) -> Result<(), Error> {
        let codes = codes();
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            let sf_offsets = self.sf_offsets[self.table_idx][self.ch[c].table_idx];
            let ch = &mut self.ch[c];
            let target = 1 - ch.scale_factor_idx;
            ch.scale_factors = target;
            if ch.reuse_sf {
                let from = ch.saved_scale_factors[ch.scale_factor_idx];
                for (sf, &offset) in ch.saved_scale_factors[target].iter_mut().zip(&sf_offsets).take(self.num_bands) {
                    *sf = from[offset];
                }
            }
            if ch.cur_subframe == 0 || b.bit() {
                if !ch.reuse_sf {
                    ch.scale_factor_step = b.read(2) as i32 + 1;
                    let mut val = 45 / ch.scale_factor_step;
                    for band in 0..self.num_bands {
                        val += codes.scale.read(b);
                        ch.saved_scale_factors[target][band] = val;
                    }
                } else {
                    let mut band = 0;
                    while band < self.num_bands {
                        let idx = codes.scale_rl.read(b);
                        let (skip, val, negative) = match idx {
                            0 => {
                                let code = b.read(14);
                                ((code & 0x3f) >> 1, (code >> 6) as i32, code & 1 == 0)
                            }
                            1 => break,
                            _ => (
                                SCALE_RL_RUN[idx as usize] as u32,
                                SCALE_RL_LEVEL[idx as usize] as i32,
                                !b.bit(),
                            ),
                        };
                        band += skip as usize;
                        if band >= self.num_bands {
                            return Err(Error("scale factor run"));
                        }
                        ch.saved_scale_factors[target][band] += if negative { -val } else { val };
                        band += 1;
                    }
                }
                ch.scale_factor_idx = target;
                ch.table_idx = self.table_idx;
                ch.reuse_sf = true;
            }
            let sf = &ch.saved_scale_factors[ch.scale_factors][..self.num_bands];
            ch.max_scale_factor = sf.iter().copied().max().unwrap_or(0);
        }
        Ok(())
    }

    fn subframe(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut offset = FRAME_SAMPLES;
        let mut subframe_len = FRAME_SAMPLES;
        let mut total_samples = FRAME_SAMPLES * self.channels;
        for c in 0..self.channels {
            let ch = &self.ch[c];
            if offset > ch.decoded_samples {
                offset = ch.decoded_samples;
                subframe_len = ch.subframe_len[ch.cur_subframe.min(MAX_SUBFRAMES - 1)];
            }
        }
        self.channels_for_cur_subframe = 0;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            total_samples -= ch.decoded_samples;
            if offset == ch.decoded_samples
                && ch.cur_subframe < ch.num_subframes
                && subframe_len == ch.subframe_len[ch.cur_subframe]
            {
                total_samples -= subframe_len;
                ch.decoded_samples += subframe_len;
                self.channel_indexes[self.channels_for_cur_subframe] = c;
                self.channels_for_cur_subframe += 1;
            }
        }
        if self.channels_for_cur_subframe == 0 {
            return Err(Error("no channel in subframe"));
        }
        if total_samples == 0 {
            self.parsed_all_subframes = true;
        }
        self.table_idx = log2(FRAME_SAMPLES / subframe_len) as usize;
        self.num_bands = self.num_sfb[self.table_idx];
        self.subframe_len = subframe_len;
        self.esc_len = log2(subframe_len - 1) + 1;

        // Extended header: fill bits.
        if b.bit() {
            let mut fill = b.read(2) as usize;
            if fill == 0 {
                let len = b.read(4);
                fill = b.read(len) as usize + 1;
            }
            b.pos += fill;
        }
        if b.bit() {
            return Err(Error("reserved bit"));
        }
        self.channel_transform(b)?;

        let mut transmit_coeffs = false;
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            self.ch[c].transmit_coefs = b.bit();
            transmit_coeffs |= self.ch[c].transmit_coefs;
        }
        if transmit_coeffs {
            self.transmit_num_vec_coeffs = b.bit();
            if self.transmit_num_vec_coeffs {
                let num_bits = log2(subframe_len.div_ceil(4)) + 1;
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    let n = (b.read(num_bits) << 2) as usize;
                    if n > subframe_len {
                        return Err(Error("vector coefficient count"));
                    }
                    self.ch[c].num_vec_coeffs = n;
                }
            } else {
                for i in 0..self.channels_for_cur_subframe {
                    self.ch[self.channel_indexes[i]].num_vec_coeffs = subframe_len;
                }
            }
            // Quantisation step (16-bit samples: 90 * 16 >> 4).
            let mut quant_step = 90;
            let mut step = b.signed(6);
            quant_step += step;
            if step == -32 || step == 31 {
                let negative = step == -32;
                let mut quant = 0;
                while b.pos + 5 < b.end {
                    step = b.read(5) as i32;
                    if step != 31 {
                        break;
                    }
                    quant += 31;
                }
                quant_step += if negative { -(quant + step) } else { quant + step };
            }
            if self.channels_for_cur_subframe == 1 {
                self.ch[self.channel_indexes[0]].quant_step = quant_step;
            } else {
                let modifier_len = b.read(3);
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    self.ch[c].quant_step = quant_step;
                    if b.bit() {
                        self.ch[c].quant_step += if modifier_len > 0 {
                            b.read(modifier_len) as i32 + 1
                        } else {
                            1
                        };
                    }
                }
            }
            self.scale_factors(b)?;
        }

        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            if self.ch[c].transmit_coefs && b.pos < b.end {
                self.coefficients(b, c)?;
            } else {
                self.ch[c].coeffs[..subframe_len].fill(0.0);
            }
        }

        // Where this subframe's samples go in the channel output.
        let at = offset + FRAME_SAMPLES / 2;
        if transmit_coeffs {
            self.inverse_channel_transform();
            // Output in [-1, 1] for 16-bit streams.
            let scale = 2.0 / subframe_len as f32 / 32768.0;
            let sfb = self.sfb_offsets[self.table_idx];
            let pow10 = pow10_table();
            let mut tmp = [0f32; FRAME_SAMPLES];
            for i in 0..self.channels_for_cur_subframe {
                let ch = &mut self.ch[self.channel_indexes[i]];
                let sf = ch.saved_scale_factors[ch.scale_factors];
                for band in 0..self.num_bands {
                    let end = sfb[band + 1].min(subframe_len);
                    let exp = ch.quant_step - (ch.max_scale_factor - sf[band]) * ch.scale_factor_step;
                    let quant = pow10_div20(pow10, exp);
                    for (t, &c) in tmp[sfb[band]..end].iter_mut().zip(&ch.coeffs[sfb[band]..end]) {
                        *t = c * quant;
                    }
                }
                imdct_half(&tmp[..subframe_len], &mut ch.out[at..at + subframe_len], scale);
            }
        } else {
            for i in 0..self.channels_for_cur_subframe {
                self.ch[self.channel_indexes[i]].out[at..at + subframe_len].fill(0.0);
            }
        }

        // Window and overlap-add with the previous block.
        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            let mut winlen = ch.prev_block_len;
            let mut start = at - winlen / 2;
            if subframe_len < winlen {
                start += (winlen - subframe_len) / 2;
                winlen = subframe_len;
            }
            window_overlap(&mut ch.out[start..start + winlen], &windows()[log2(winlen) as usize - 7]);
            ch.prev_block_len = subframe_len;
        }

        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            if ch.cur_subframe >= ch.num_subframes {
                return Err(Error("subframe overrun"));
            }
            ch.cur_subframe += 1;
        }
        if b.overread() {
            return Err(Error("subframe overread"));
        }
        Ok(())
    }

    fn inverse_channel_transform(&mut self) {
        if !self.transform || self.channels_for_cur_subframe != 2 {
            return;
        }
        let sfb = self.sfb_offsets[self.table_idx];
        let [a, b] = &mut self.ch;
        for band in 0..self.num_bands {
            let start = sfb[band];
            let end = sfb[band + 1].min(self.subframe_len);
            if start >= end {
                continue;
            }
            if self.transform_band[band] {
                for (ac, bc) in a.coeffs[start..end].iter_mut().zip(&mut b.coeffs[start..end]) {
                    let (l, r) = (*ac, *bc);
                    (*ac, *bc) = (l - r, l + r);
                }
            } else {
                for ac in &mut a.coeffs[start..end] {
                    *ac *= 181.0 / 128.0;
                }
                for bc in &mut b.coeffs[start..end] {
                    *bc *= 181.0 / 128.0;
                }
            }
        }
    }
}

/// Precomputed `10^(exp / 20)` for `exp in -256..256`, computed with the
/// exact same `powf` expression as dequantisation for bit-identical results.
fn pow10_table() -> &'static [f32; 512] {
    static POW10: OnceLock<[f32; 512]> = OnceLock::new();
    POW10.get_or_init(|| std::array::from_fn(|i| 10f32.powf((i as i32 - 256) as f32 / 20.0)))
}

#[inline(always)]
fn pow10_div20(table: &[f32; 512], exp: i32) -> f32 {
    let idx = exp.wrapping_add(256) as u32;
    if idx < 512 {
        table[idx as usize]
    } else {
        10f32.powf(exp as f32 / 20.0)
    }
}

/// Sine windows for blocks of 128, 256 and 512 samples.
fn windows() -> &'static [Vec<f32>; 3] {
    static WINDOWS: OnceLock<[Vec<f32>; 3]> = OnceLock::new();
    WINDOWS.get_or_init(|| [sine_window(128), sine_window(256), sine_window(512)])
}

/// FFmpeg's `vector_fmul_window` in place: the first half of `block` holds
/// the previous block's tail, the second half the current block's head.
fn window_overlap(block: &mut [f32], window: &[f32]) {
    let len = block.len() / 2;
    let (lo, hi) = block.split_at_mut(len);
    let (wlo, whi) = window.split_at(len);
    #[cfg(target_arch = "x86_64")]
    if len >= 8 && whi.len() >= len && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified; `lo`, `hi`, `wlo`, `whi` each hold at least `len` floats.
        unsafe {
            window_overlap_avx2(lo, hi, wlo, whi, len);
        }
        return;
    }
    window_overlap_scalar(lo, hi, wlo, whi, len);
}

#[inline]
fn window_overlap_scalar(lo: &mut [f32], hi: &mut [f32], wlo: &[f32], whi: &[f32], len: usize) {
    for k in 0..len {
        let j = len - 1 - k;
        let (s0, s1) = (lo[k], hi[j]);
        let (wi, wj) = (wlo[k], whi[j]);
        lo[k] = s0 * wj - s1 * wi;
        hi[j] = s0 * wi + s1 * wj;
    }
}

/// 8-wide AVX2 `vector_fmul_window` using separate mul/add/sub (never FMA) so
/// every output sample matches scalar IEEE-754 bits.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn window_overlap_avx2(
    lo: &mut [f32],
    hi: &mut [f32],
    wlo: &[f32],
    whi: &[f32],
    len: usize,
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_permutevar8x32_ps, _mm256_setr_epi32,
        _mm256_storeu_ps, _mm256_sub_ps,
    };

    debug_assert!(lo.len() >= len && hi.len() >= len && wlo.len() >= len && whi.len() >= len);
    let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let lp = lo.as_mut_ptr();
    let hp = hi.as_mut_ptr();
    let wlp = wlo.as_ptr();
    let whp = whi.as_ptr();
    let mut k = 0;
    while k + 8 <= len {
        let j_start = len - 8 - k;
        // SAFETY: `k + 8 <= len` and `j_start + 8 <= len`, and `lo`/`hi` are disjoint halves.
        unsafe {
            let s0 = _mm256_loadu_ps(lp.add(k));
            let s1 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(hp.add(j_start)), rev);
            let wi = _mm256_loadu_ps(wlp.add(k));
            let wj = _mm256_permutevar8x32_ps(_mm256_loadu_ps(whp.add(j_start)), rev);

            let out_lo = _mm256_sub_ps(_mm256_mul_ps(s0, wj), _mm256_mul_ps(s1, wi));
            let out_hi = _mm256_add_ps(_mm256_mul_ps(s0, wi), _mm256_mul_ps(s1, wj));

            _mm256_storeu_ps(lp.add(k), out_lo);
            _mm256_storeu_ps(hp.add(j_start), _mm256_permutevar8x32_ps(out_hi, rev));
        }
        k += 8;
    }
    while k < len {
        let j = len - 1 - k;
        let (s0, s1) = (lo[k], hi[j]);
        let (wi, wj) = (wlo[k], whi[j]);
        lo[k] = s0 * wj - s1 * wi;
        hi[j] = s0 * wi + s1 * wj;
        k += 1;
    }
}

#[inline(always)]
fn to_i16(v: f32) -> i16 {
    (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}

/// Appends `samples` converted via [`to_i16`] to `out`, using AVX2 round-half-away-from-zero
/// when available (eliminating scalar `roundf` calls and per-sample `Vec::push` checks).
fn append_pcm_mono(samples: &[f32], out: &mut Vec<i16>) {
    let n = samples.len();
    out.reserve(n);
    let base = out.len();
    let dst = out.spare_capacity_mut()[..n].as_mut_ptr().cast::<i16>();
    #[cfg(target_arch = "x86_64")]
    if n >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 verified; `dst` has capacity for `n` `i16`s and does not alias `samples`.
        unsafe {
            convert_pcm_mono_avx2(samples, dst);
            out.set_len(base + n);
        }
        return;
    }
    for (i, &v) in samples.iter().enumerate() {
        // SAFETY: `i < n`, reserved above.
        unsafe {
            dst.add(i).write(to_i16(v));
        }
    }
    // SAFETY: all `n` elements in `base..base + n` were initialized above.
    unsafe {
        out.set_len(base + n);
    }
}

/// Appends interleaved stereo `(left, right)` samples converted via [`to_i16`] to `out`.
fn append_pcm_stereo(left: &[f32], right: &[f32], out: &mut Vec<i16>) {
    let n = left.len().min(right.len());
    let total = n * 2;
    out.reserve(total);
    let base = out.len();
    let dst = out.spare_capacity_mut()[..total].as_mut_ptr().cast::<i16>();
    #[cfg(target_arch = "x86_64")]
    if n >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 verified; `dst` has capacity for `2 * n` `i16`s and does not alias inputs.
        unsafe {
            convert_pcm_stereo_avx2(&left[..n], &right[..n], dst);
            out.set_len(base + total);
        }
        return;
    }
    for i in 0..n {
        // SAFETY: `2 * i + 1 < total`, reserved above.
        unsafe {
            dst.add(2 * i).write(to_i16(left[i]));
            dst.add(2 * i + 1).write(to_i16(right[i]));
        }
    }
    // SAFETY: all `total` elements in `base..base + total` were initialized above.
    unsafe {
        out.set_len(base + total);
    }
}

/// Bit-exact AVX2 conversion matching `(v * 32768.0).round().clamp(-32768.0, 32767.0) as i16`
/// for every `f32` bit pattern (including halfways, `±Inf`, and `NaN -> 0`).
///
/// # Safety
/// CPU must support AVX2; `dst` must be writable for `samples.len()` `i16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn convert_pcm_mono_avx2(samples: &[f32], dst: *mut i16) {
    use std::arch::x86_64::{
        __m256i, _CMP_ORD_Q, _MM_FROUND_NO_EXC, _MM_FROUND_TO_ZERO, _mm256_add_ps, _mm256_and_ps,
        _mm256_and_si256, _mm256_castps_si256, _mm256_cmp_ps, _mm256_cvttps_epi32, _mm256_loadu_ps,
        _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_or_ps, _mm256_packs_epi32,
        _mm256_permute4x64_epi64, _mm256_round_ps, _mm256_set1_ps, _mm256_storeu_si256,
    };

    let scale = _mm256_set1_ps(32768.0f32);
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let half_m_ulp = _mm256_set1_ps(f32::from_bits(0x3EFF_FFFF));
    let min_v = _mm256_set1_ps(-32768.0f32);
    let max_v = _mm256_set1_ps(32767.0f32);

    macro_rules! cvt8 {
        ($v:expr) => {{
            let x = _mm256_mul_ps($v, scale);
            let bias = _mm256_or_ps(_mm256_and_ps(x, sign_mask), half_m_ulp);
            let rounded =
                _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(_mm256_add_ps(x, bias));
            let clamped = _mm256_max_ps(_mm256_min_ps(rounded, max_v), min_v);
            let ord = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_ORD_Q>(x, x));
            _mm256_and_si256(_mm256_cvttps_epi32(clamped), ord)
        }};
    }

    let n = samples.len();
    let sp = samples.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`; `sp[i..i+16]` readable and `dst[i..i+16]` writable.
        unsafe {
            let a = cvt8!(_mm256_loadu_ps(sp.add(i)));
            let b = cvt8!(_mm256_loadu_ps(sp.add(i + 8)));
            let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(a, b));
            _mm256_storeu_si256(dst.add(i).cast::<__m256i>(), packed);
        }
        i += 16;
    }
    while i < n {
        // SAFETY: `i < n`; `dst.add(i)` writable.
        unsafe {
            dst.add(i).write(to_i16(*sp.add(i)));
        }
        i += 1;
    }
}

/// Bit-exact AVX2 stereo conversion + interleaving into `dst`.
///
/// # Safety
/// CPU must support AVX2; `left.len() == right.len()` and `dst` must be writable
/// for `2 * left.len()` `i16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn convert_pcm_stereo_avx2(left: &[f32], right: &[f32], dst: *mut i16) {
    use std::arch::x86_64::{
        __m256i, _CMP_ORD_Q, _MM_FROUND_NO_EXC, _MM_FROUND_TO_ZERO, _mm256_add_ps, _mm256_and_ps,
        _mm256_and_si256, _mm256_castps_si256, _mm256_cmp_ps, _mm256_cvttps_epi32, _mm256_loadu_ps,
        _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_or_ps, _mm256_packs_epi32,
        _mm256_round_ps, _mm256_set1_ps, _mm256_storeu_si256, _mm256_unpackhi_epi32,
        _mm256_unpacklo_epi32,
    };

    let scale = _mm256_set1_ps(32768.0f32);
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let half_m_ulp = _mm256_set1_ps(f32::from_bits(0x3EFF_FFFF));
    let min_v = _mm256_set1_ps(-32768.0f32);
    let max_v = _mm256_set1_ps(32767.0f32);

    macro_rules! cvt8 {
        ($v:expr) => {{
            let x = _mm256_mul_ps($v, scale);
            let bias = _mm256_or_ps(_mm256_and_ps(x, sign_mask), half_m_ulp);
            let rounded =
                _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(_mm256_add_ps(x, bias));
            let clamped = _mm256_max_ps(_mm256_min_ps(rounded, max_v), min_v);
            let ord = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_ORD_Q>(x, x));
            _mm256_and_si256(_mm256_cvttps_epi32(clamped), ord)
        }};
    }

    let n = left.len();
    let lp = left.as_ptr();
    let rp = right.as_ptr();
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`; `lp/rp[i..i+8]` readable and `dst[2*i..2*i+16]` writable.
        unsafe {
            let l = cvt8!(_mm256_loadu_ps(lp.add(i)));
            let r = cvt8!(_mm256_loadu_ps(rp.add(i)));
            let lo = _mm256_unpacklo_epi32(l, r);
            let hi = _mm256_unpackhi_epi32(l, r);
            let interleaved = _mm256_packs_epi32(lo, hi);
            _mm256_storeu_si256(dst.add(2 * i).cast::<__m256i>(), interleaved);
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`; `dst[2*i..2*i+2]` writable.
        unsafe {
            dst.add(2 * i).write(to_i16(*lp.add(i)));
            dst.add(2 * i + 1).write(to_i16(*rp.add(i)));
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes `value` as `n` bits, MSB first, at bit `pos`.
    fn put_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
        for i in 0..n as usize {
            if value >> (n as usize - 1 - i) & 1 == 1 {
                data[(pos + i) / 8] |= 1 << (7 - (pos + i) % 8);
            }
        }
    }

    /// A damaged packet whose first frame says it is 0 bits long: finding
    /// the frame after a later one must give up, not walk in place forever
    /// (found by random-input testing).
    #[test]
    fn a_zero_length_frame_before_the_start_ends_the_search() {
        let mut data = vec![0u8; PACKET_BYTES];
        // Two frames, the first at payload bit 0; its 15-bit length stays 0.
        put_bits(&mut data, 0, 32, 2 << 26);
        let start = HEADER_BITS + 100;
        put_bits(&mut data, start, LENGTH_BITS, 200);
        let frame = read_frame(&data, start).expect("the frame at `start` is well formed");
        assert_eq!(frame.bits, 200);
        assert_eq!(frame.next, None);
    }

    /// A frame that crosses a packet where no frame begins (a full
    /// continuation) and ends in another such packet, followed by padding: the
    /// next frame is the first one of the next packet that has frames, not the
    /// padding the frame ended in.
    #[test]
    fn the_frame_after_continuation_packets_starts_in_the_next_packet_with_frames() {
        let mut data = vec![0u8; 4 * PACKET_BYTES];
        let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
        put_bits(&mut data, 0, 32, header(2, 0));
        // Packet 1 is all of one frame; packet 2 holds only its last 64 bits.
        put_bits(&mut data, PACKET_BITS, 32, header(0, 0x7fff));
        put_bits(&mut data, 2 * PACKET_BITS, 32, header(0, 64));
        put_bits(&mut data, 3 * PACKET_BITS, 32, header(1, 0));
        // A first frame of 16000 bits, then one from the end of its payload
        // through packets 1 and 2.
        let second = HEADER_BITS + 16000;
        put_bits(&mut data, HEADER_BITS, LENGTH_BITS, 16000);
        let tail = PACKET_BITS - second;
        let bits = tail + (PACKET_BITS - HEADER_BITS) + 64;
        put_bits(&mut data, second, LENGTH_BITS, bits as u32);
        put_bits(&mut data, 3 * PACKET_BITS + HEADER_BITS, LENGTH_BITS, 100);
        let first = read_frame(&data, HEADER_BITS).unwrap();
        assert_eq!(first.next, Some(second));
        let frame = read_frame(&data, second).unwrap();
        assert_eq!(frame.bits, bits);
        assert_eq!(frame.next, Some(3 * PACKET_BITS + HEADER_BITS));
        assert_eq!(read_frame(&data, 3 * PACKET_BITS + HEADER_BITS).unwrap().next, None);
    }

    /// The direct sum `imdct_half` stands for (FFmpeg's naive inverse MDCT:
    /// the standard formula, negated).
    fn imdct_reference(input: &[f32]) -> Vec<f32> {
        let n = input.len();
        (0..n)
            .map(|j| {
                let t = (j + n / 2) as f64 + 0.5 + n as f64 / 2.0;
                -(input
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| x as f64 * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos())
                    .sum::<f64>() as f32)
            })
            .collect()
    }

    #[test]
    fn fast_imdct_matches_the_direct_sum() {
        for n in [128usize, 256, 512] {
            let input: Vec<f32> = (0..n).map(|i| ((i * 7919) % 97) as f32 - 48.0).collect();
            let mut fast = vec![0f32; n];
            imdct_half(&input, &mut fast, 1.0);
            let reference = imdct_reference(&input);
            for (a, b) in fast.iter().zip(&reference) {
                assert!((a - b).abs() < 1e-2 * (1.0 + b.abs()), "n {n}: {a} vs {b}");
            }
        }
    }

    /// The transform as it was before [`Rotations`]: every rotation worked
    /// out again on each call, the FFT on two fresh buffers.
    fn imdct_half_untabled(input: &[f32], out: &mut [f32], scale: f32) {
        let n = input.len();
        let m = n / 2;
        let mut re = vec![0f64; m];
        let mut im = vec![0f64; m];
        for k in 0..m {
            let (a, b) = (input[2 * k] as f64, input[n - 1 - 2 * k] as f64);
            let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
            (re[k], im[k]) = (a * c - b * s, a * s + b * c);
        }
        let mut j = 0;
        for i in 1..m {
            let mut bit = m >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= m {
            let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
            for start in (0..m).step_by(len) {
                let (mut cr, mut ci) = (1.0, 0.0);
                for k in 0..len / 2 {
                    let (a, b) = (start + k, start + k + len / 2);
                    let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                    (re[b], im[b]) = (re[a] - tr, im[a] - ti);
                    (re[a], im[a]) = (re[a] + tr, im[a] + ti);
                    (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
                }
            }
            len <<= 1;
        }
        for k in 0..m {
            let (s, c) = (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
            let (wr, wi) = (re[k] * c - im[k] * s, re[k] * s + im[k] * c);
            out[n - 1 - 2 * k] = (wr as f32) * scale;
            out[2 * k] = -(wi as f32) * scale;
        }
    }

    /// Pseudo-random coefficients spread over many magnitudes, as dequantised
    /// subframes are.
    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let mantissa = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                mantissa * 2f32.powi((state % 24) as i32 - 4)
            })
            .collect()
    }

    /// The tables change nothing: every subframe size (and sizes the decoder
    /// never uses, which build their tables on the spot) gives the bits the
    /// untabled transform gives.
    #[test]
    fn tabled_imdct_gives_the_same_bits() {
        for n in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            for seed in 0..16 {
                let input = noise(n, seed * 7919 + n as u64);
                let scale = 2.0 / n as f32 / 32768.0;
                let mut tabled = vec![0f32; n];
                let mut untabled = vec![0f32; n];
                imdct_half(&input, &mut tabled, scale);
                imdct_half_untabled(&input, &mut untabled, scale);
                let tabled: Vec<u32> = tabled.iter().map(|v| v.to_bits()).collect();
                let untabled: Vec<u32> = untabled.iter().map(|v| v.to_bits()).collect();
                assert_eq!(tabled, untabled, "n {n}, seed {seed}");
            }
        }
        let mut out = [0f32; 0];
        imdct_half(&[], &mut out, 1.0);
    }

    /// The cached tables are the ones the sizes ask for.
    #[test]
    fn cached_rotations_match_their_sizes() {
        for (r, n) in rotations().iter().zip([128usize, 256, 512]) {
            let fresh = Rotations::new(n);
            assert_eq!((&r.pre_re, &r.pre_im), (&fresh.pre_re, &fresh.pre_im));
            assert_eq!((&r.post_re, &r.post_im), (&fresh.post_re, &fresh.post_im));
            assert_eq!(r.reversed, fresh.reversed);
            assert_eq!(
                (&r.twiddle_re, &r.twiddle_im),
                (&fresh.twiddle_re, &fresh.twiddle_im)
            );
            assert_eq!(r.pre_re.len(), n / 2);
            assert_eq!(r.twiddle_re.len(), n / 2 - 1);
            // The order is a permutation that undoes itself.
            for (i, &to) in r.reversed.iter().enumerate() {
                assert_eq!(r.reversed[to as usize] as usize, i);
            }
        }
    }

    /// Release benchmark of one inverse transform per subframe size, tabled
    /// against untabled:
    /// `cargo test --release -p portside-formats imdct_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn imdct_throughput() {
        for n in [128usize, 256, 512] {
            let inputs: Vec<Vec<f32>> = (0..64).map(|seed| noise(n, seed)).collect();
            let mut out = vec![0f32; n];
            let rounds = 20_000;
            let mut time = |f: fn(&[f32], &mut [f32], f32)| {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let started = std::time::Instant::now();
                    for i in 0..rounds {
                        f(
                            std::hint::black_box(&inputs[i % inputs.len()]),
                            &mut out,
                            1.0,
                        );
                        std::hint::black_box(&out);
                    }
                    best = best.min(started.elapsed().as_secs_f64() * 1e9 / rounds as f64);
                }
                best
            };
            let before = time(imdct_half_untabled);
            let after = time(imdct_half);
            println!(
                "n {n}: untabled {before:.0} ns, tabled {after:.0} ns, {:.1}x",
                before / after
            );
        }
    }

    /// Windowed MDCT blocks of a signal, put back together the way the
    /// decoder does (half IMDCT, then window and overlap), give the signal.
    #[test]
    fn imdct_and_window_reconstruct_a_signal() {
        let n = 256;
        let signal: Vec<f32> = (0..n * 6).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        // The 2n-sample sine window; its rising half is `sine_window(n)`.
        let window = |i: usize| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin();
        let mut out = vec![0f32; n * 7];
        for block in 0..5 {
            let base = block * n;
            let coeffs: Vec<f32> = (0..n)
                .map(|k| {
                    (0..2 * n)
                        .map(|i| {
                            let t = i as f64 + 0.5 + n as f64 / 2.0;
                            // FFmpeg's forward MDCT pairs with its inverse
                            // by sign.
                            -signal[base + i] as f64
                                * window(i)
                                * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos()
                        })
                        .sum::<f64>() as f32
                })
                .collect();
            // The half output is the middle of the 2n window.
            let at = base + n / 2;
            imdct_half(&coeffs, &mut out[at..at + n], 2.0 / n as f32);
            if block > 0 {
                window_overlap(&mut out[at - n / 2..at + n / 2], &sine_window(n));
            }
        }
        for i in n..5 * n {
            assert!((out[i] - signal[i]).abs() < 1e-3, "{i}: {} vs {}", out[i], signal[i]);
        }
    }

    #[test]
    fn packet_rejects_out_of_range_indices_and_partial_headers() {
        assert!(packet(&[0; 4], usize::MAX / PACKET_BYTES + 1).is_none());
        assert!(packet(&[0; 3], 0).is_none());
    }

    #[test]
    fn payload_bytes_match_bit_reads_at_packet_edges() {
        let mut data: Vec<u8> = (0..3 * PACKET_BYTES).map(|i| (i * 37 + 11) as u8).collect();
        data[..4].copy_from_slice(&1u32.to_be_bytes()); // packet 1 belongs to another stream
        data[PACKET_BYTES..2 * PACKET_BYTES].fill(0xee);
        for edge in [HEADER_BITS + 8, PACKET_BITS, 3 * PACKET_BITS] {
            for pos in edge - 8..=edge {
                let mut bytes = Cursor { data: &data, pos };
                let mut bits = Cursor { data: &data, pos };
                let expected = bits.bits(8).map(|v| v as u8);
                assert_eq!(bytes.byte(), expected, "bit {pos}");
                if expected.is_some() {
                    assert_eq!(bytes.pos, bits.pos);
                }
            }
        }
    }

    #[test]
    fn packet_headers_and_frame_walk() {
        // Two packets: frame A (100 bits) and B (16300 bits, crossing into
        // packet 1 by 48 bits), then C (60 bits) in packet 1; the rest is
        // padding.
        let mut data = vec![0xffu8; 2 * PACKET_BYTES];
        let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
        let bits = [(0, header(2, 0), 32), (PACKET_BITS, header(1, 48), 32)];
        let put = |data: &mut Vec<u8>, at: usize, value: u32, width: u32| {
            for i in 0..width as usize {
                let bit = (value >> (width as usize - 1 - i)) & 1;
                let p = at + i;
                data[p / 8] = (data[p / 8] & !(1 << (7 - p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };
        for &(at, v, w) in &bits {
            put(&mut data, at, v, w);
        }
        put(&mut data, 32, 100, 15);
        put(&mut data, 132, 16300, 15);
        let c_start = PACKET_BITS + 32 + 48;
        put(&mut data, c_start, 60, 15);
        let a = read_frame(&data, 32).unwrap();
        assert_eq!((a.bits, a.next), (100, Some(132)));
        let b = read_frame(&data, 132).unwrap();
        assert_eq!((b.bits, b.next), (16300, Some(c_start)));
        // Its last bits come from after packet 1's header.
        assert_eq!(b.data.len(), 16300usize.div_ceil(8));
        assert_eq!(b.data.last(), Some(&0xf0)); // unused bits stay zero
        let c = read_frame(&data, c_start).unwrap();
        assert_eq!(c.bits, 60);
        // C was packet 1's only frame: the next would be in packet 2.
        assert_eq!(c.next, None);
    }

    /// Deterministic noise: xorshift64, as in BCPack's noise test.
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A number below `n`.
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        /// `len` bytes of even noise, or of mostly zeros (`density` 1) or
        /// mostly ones (2), which take other paths through a frame.
        fn bytes(&mut self, len: usize, density: usize) -> Vec<u8> {
            (0..len)
                .map(|_| {
                    let r = self.next();
                    let (a, b, c) = (r as u8, (r >> 8) as u8, (r >> 16) as u8);
                    match density {
                        0 => a,
                        1 => a & b & c,
                        _ => a | b | c,
                    }
                })
                .collect()
        }
    }

    /// Writes `value` as `n` bits, MSB first, at bit `pos`, over what is there.
    fn set_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
        for i in 0..n as usize {
            let (p, bit) = (pos + i, (value >> (n as usize - 1 - i)) & 1);
            data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
        }
    }

    /// `packets` packets of one stream: back-to-back frames of noise after
    /// their length fields, 300 to 4299 bits long (so every packet but the
    /// last has a frame start, and at most 55 do), then padding of ones.
    /// The headers count the frames that begin in each packet. Also gives
    /// the number of frames.
    fn noise_stream(noise: &mut Noise, packets: usize, density: usize) -> (Vec<u8>, usize) {
        const PAYLOAD: usize = PACKET_BITS - HEADER_BITS;
        let mut data = noise.bytes(packets * PACKET_BYTES, density);
        // Where payload bit `q` of the stream is in the buffer.
        let at = |q: usize| q / PAYLOAD * PACKET_BITS + HEADER_BITS + q % PAYLOAD;
        let mut headers = vec![(0u32, 0u32); packets];
        let (mut q, mut frames) = (0, 0);
        loop {
            let len = 300 + noise.below(4000);
            if q + len > packets * PAYLOAD {
                break;
            }
            let header = &mut headers[q / PAYLOAD];
            if header.0 == 0 {
                header.1 = (q % PAYLOAD) as u32;
            }
            header.0 += 1;
            for i in 0..LENGTH_BITS {
                let bit = (len >> (LENGTH_BITS - 1 - i)) as u32 & 1;
                set_bits(&mut data, at(q + i as usize), 1, bit);
            }
            q += len;
            frames += 1;
        }
        for padding in q..packets * PAYLOAD {
            set_bits(&mut data, at(padding), 1, 1);
        }
        for (p, &(count, first)) in headers.iter().enumerate() {
            set_bits(&mut data, p * PACKET_BITS, 32, count << 26 | first << 11);
        }
        (data, frames)
    }

    /// Packets of noise, streams of frames of noise, and such streams with
    /// headers and bits damaged: walking the frames from the first packet
    /// and decoding each, mono and stereo, gives a frame of samples per
    /// frame and ends within the frames the buffer can hold (each is over
    /// 15 bits and the walk only moves on).
    #[test]
    fn noise_packets_walk_and_decode() {
        let mut noise = Noise(0x2545_f491_4f6c_dd1d);
        for round in 0..60 {
            let packets = 1 + round % 4;
            let density = [0, 0, 1, 2][round / 3 % 4];
            let (mut data, written) = match round % 3 {
                0 => (noise.bytes(packets * PACKET_BYTES, density), 0),
                _ => noise_stream(&mut noise, packets, density),
            };
            if round % 3 == 2 {
                for _ in 0..1 + noise.below(3) {
                    let p = noise.below(packets);
                    set_bits(&mut data, p * PACKET_BITS, 32, noise.next() as u32);
                }
                for _ in 0..noise.below(16) {
                    let bit = noise.below(data.len() * 8);
                    data[bit / 8] ^= 0x80 >> (bit % 8);
                }
            }
            let budget = data.len() * 8 / 16;
            for channels in [1, 2] {
                let mut decoder = Decoder::new(channels, 48_000);
                let per_frame = FRAME_SAMPLES * channels;
                let (mut pcm, mut frames) = (Vec::new(), 0);
                let mut at = packet(&data, 0).map(|p| HEADER_BITS + p.first_frame_bit as usize);
                while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                    frames += 1;
                    let moves_on = frame.next.is_none_or(|next| next > frame.start);
                    assert!(frames <= budget && moves_on, "round {round}");
                    let _ = decoder.decode(&frame.data, frame.bits, &mut pcm);
                    assert_eq!(pcm.len(), frames * per_frame, "round {round}");
                    at = frame.next;
                }
                if round % 3 == 1 {
                    // A clean stream: every frame is walked.
                    assert_eq!(frames, written, "round {round}");
                }
                decoder.flush(&mut pcm);
                assert_eq!(pcm.len(), frames * per_frame + per_frame / 2);
            }
        }
    }

    /// Frames of noise, mono and stereo at each sample rate, with bit
    /// counts up to the end of the data: every decode gives one frame of
    /// samples, whether the frame decodes or not.
    #[test]
    fn noise_frames_decode_to_a_frame_of_samples() {
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        for channels in [1, 2] {
            for rate in [24_000, 32_000, 44_100, 48_000] {
                let mut decoder = Decoder::new(channels, rate);
                let mut pcm = Vec::new();
                for round in 0..48 {
                    let data = noise.bytes(round * 89 % 4096, [0, 0, 1, 2][round % 4]);
                    let bits = match round % 2 {
                        0 => data.len() * 8,
                        _ => noise.below(data.len() * 8 + 1),
                    };
                    pcm.clear();
                    let _ = decoder.decode(&data, bits, &mut pcm);
                    assert_eq!(
                        pcm.len(),
                        FRAME_SAMPLES * channels,
                        "{channels} channels, {rate} Hz, round {round}"
                    );
                    if round % 16 == 15 {
                        decoder.reset();
                    }
                }
                pcm.clear();
                decoder.flush(&mut pcm);
                assert_eq!(pcm.len(), FRAME_SAMPLES / 2 * channels);
            }
        }
    }

    /// Bit counts past the end of a frame's data, up to `usize::MAX`: the
    /// decoding ends, with a frame of samples. A stereo tile header that ran
    /// out of data used to loop on the zeros past it for good (found by
    /// this test).
    #[test]
    fn noise_frames_with_bit_counts_past_the_data() {
        let mut noise = Noise(0xd1b5_4a32_d192_ed03);
        for channels in [1, 2] {
            let mut decoder = Decoder::new(channels, 48_000);
            let mut pcm = Vec::new();
            for round in 0..48 {
                let len = [0, 1, 2, 3, 5, 8, 40, 300][round % 8];
                let data = noise.bytes(len, [0, 0, 1, 2][round / 8 % 4]);
                let bits = match round % 3 {
                    0 => data.len() * 8 + 1 + noise.below(1 << 16),
                    1 => usize::MAX / 2 + noise.below(1 << 20),
                    _ => usize::MAX,
                };
                pcm.clear();
                let _ = decoder.decode(&data, bits, &mut pcm);
                assert_eq!(
                    pcm.len(),
                    FRAME_SAMPLES * channels,
                    "{channels} channels, round {round}"
                );
            }
        }
    }

    /// `read_frame` from any bit of a buffer of noise and past it, and
    /// `packet` at any index: a frame read stays inside its limits.
    #[test]
    fn noise_offsets_read_a_frame_or_nothing() {
        let mut noise = Noise(0x6a09_e667_f3bc_c908);
        for round in 0..24 {
            let packets = 1 + round % 3;
            let data = noise.bytes(packets * PACKET_BYTES, [0, 0, 1, 2][round % 4]);
            let all = data.len() * 8;
            let edges = [
                0,
                1,
                HEADER_BITS - 1,
                HEADER_BITS,
                PACKET_BITS - LENGTH_BITS as usize,
                PACKET_BITS - 1,
                PACKET_BITS,
                all - 1,
                all,
                all + 1,
                usize::MAX / 2,
                usize::MAX - PACKET_BITS + 1,
                usize::MAX,
            ];
            let mut starts = edges.to_vec();
            starts.extend((0..32).map(|_| noise.below(all)));
            for start in starts {
                if let Some(frame) = read_frame(&data, start) {
                    let lengths = LENGTH_BITS as usize + 1..0x7fff;
                    assert!(lengths.contains(&frame.bits), "start {start}");
                    assert_eq!(frame.data.len(), frame.bits.div_ceil(8));
                    if let Some(next) = frame.next {
                        assert!(next > start && next / 8 < data.len(), "start {start}");
                    }
                }
            }
            let far = usize::MAX / PACKET_BYTES;
            for index in [0, packets - 1, packets, far, usize::MAX] {
                assert_eq!(packet(&data, index).is_some(), index < packets, "{index}");
            }
        }
    }

    /// Walks and decodes saved input buffers (`PORTSIDE_XMA_STREAMS=<dir>` of
    /// `*.xma` files with their `*.ctx` context words, made outside the
    /// repository): the frames walked from the first packet must be the
    /// frames the packet headers count, and every frame must decode.
    #[test]
    #[ignore = "needs streams outside the repository"]
    fn walks_saved_streams() {
        let dir = std::env::var("PORTSIDE_XMA_STREAMS").unwrap();
        let mut bad = 0;
        let mut streams = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "xma") {
                continue;
            }
            streams += 1;
            let data = std::fs::read(&path).unwrap();
            let counted: u32 = (0..data.len() / PACKET_BYTES)
                .map(|i| packet(&data, i).unwrap().frames)
                .sum();
            // Context word 1: sample rate in bits 27-28, stereo in bit 29.
            let ctx = std::fs::read(path.with_extension("ctx")).unwrap();
            let word = u32::from_le_bytes(ctx[4..8].try_into().unwrap());
            let rate = [24_000, 32_000, 44_100, 48_000][(word >> 27 & 3) as usize];
            let mut decoder = Decoder::new(1 + (word >> 29 & 1) as usize, rate);
            let (mut walked, mut errors, mut peak, mut pcm) = (0, 0, 0i16, Vec::new());
            let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
            while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                pcm.clear();
                errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as u32;
                peak = pcm.iter().fold(peak, |p, s| p.max(s.saturating_abs()));
                walked += 1;
                at = frame.next;
            }
            println!(
                "{}: {} packets, {counted} frames counted, {walked} walked, {errors} bad, peak {peak}",
                path.display(),
                data.len() / PACKET_BYTES
            );
            bad += u32::from(walked != counted || errors > 0);
        }
        assert!(streams > 0, "PORTSIDE_XMA_STREAMS contains no .xma files");
        assert_eq!(bad, 0);
    }

    /// Decodes a stream's packets and compares with a reference decode of
    /// the same file (16-bit PCM): `PORTSIDE_XMA_REFERENCE=<dir>` holding
    /// `mono.xmadata`/`mono.ref` and `stereo.xmadata`/`stereo.ref` (made
    /// outside the repository).
    #[test]
    #[ignore = "needs reference files outside the repository"]
    fn matches_a_reference_decoder() {
        let dir = std::path::PathBuf::from(std::env::var("PORTSIDE_XMA_REFERENCE").unwrap());
        for (name, channels) in [("mono", 1), ("stereo", 2)] {
            let data = std::fs::read(dir.join(format!("{name}.xmadata"))).unwrap();
            let reference: Vec<i16> = std::fs::read(dir.join(format!("{name}.ref")))
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| i16::from_le_bytes(b))
                .collect();
            let mut decoder = Decoder::new(channels, 48_000);
            let mut pcm = Vec::new();
            let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
            let mut errors = 0;
            while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as usize;
                at = frame.next;
            }
            // Find the decoder delay, then measure the error.
            let best = (0..2048 / channels)
                .map(|d| {
                    let n = reference.len().min(pcm.len() - d * channels);
                    let e: f64 = (0..n)
                        .map(|i| (pcm[d * channels + i] as f64 - reference[i] as f64).powi(2))
                        .sum();
                    (e, d, n)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap();
            let signal: f64 = reference.iter().map(|&s| (s as f64).powi(2)).sum();
            let snr = 10.0 * (signal / best.0.max(1.0)).log10();
            println!(
                "{name}: {} samples, {errors} bad frames, delay {} samples, SNR {snr:.1} dB",
                pcm.len() / channels,
                best.1
            );
            assert!(errors == 0 && snr > 40.0);
        }
    }

    #[test]
    fn vlc_fast_lookup_matches_binary_search() {
        let c = codes();
        let tables: [&Vlc; 7] = [
            &c.scale,
            &c.scale_rl,
            &c.coef[0],
            &c.coef[1],
            &c.vec4,
            &c.vec2,
            &c.vec1,
        ];
        let check = |vlc: &Vlc, v: u32| {
            let mut bytes = [0u8; 8];
            bytes[..4].copy_from_slice(&v.to_be_bytes());
            let mut b = Bits {
                data: &bytes,
                pos: 0,
                end: 64,
            };
            let sym = vlc.read(&mut b);
            let idx = vlc.codes.partition_point(|entry| entry.0 <= v) - 1;
            let (_, want_len, want_sym) = vlc.codes[idx];
            assert_eq!((sym, b.pos), (want_sym, usize::from(want_len)), "v={v:#010x}");
        };
        for vlc in tables {
            for &(code, len, _) in &vlc.codes {
                check(vlc, code);
                if len < 32 {
                    let span_mask = (1u32 << (32 - len)) - 1;
                    check(vlc, code | (span_mask & 0x5555_5555));
                    check(vlc, code | span_mask);
                }
            }
            for prefix in 0..VLC_FAST_SIZE as u32 {
                let base = prefix << (32 - VLC_FAST_BITS);
                check(vlc, base);
                check(vlc, base | 0x003f_ffff);
                check(vlc, base | 0x007f_ffff);
            }
        }
    }

    #[test]
    fn bits_peek32_and_bit_match_byte_fallback() {
        let mut rng = Noise(0x1234_5678_9abc_def1);
        for len in 0..=24 {
            let data = rng.bytes(len, 0);
            for pos in 0..=(len + 3) * 8 {
                let b = Bits {
                    data: &data,
                    pos,
                    end: len * 8,
                };
                let got = b.peek32();
                let mut ref_v = 0u64;
                let byte = pos / 8;
                for i in 0..5 {
                    ref_v = (ref_v << 8) | u64::from(*data.get(byte + i).unwrap_or(&0));
                }
                let want = ((ref_v << (24 + pos % 8)) >> 32) as u32;
                assert_eq!(got, want, "len={len} pos={pos}");

                let mut b_bit = Bits {
                    data: &data,
                    pos,
                    end: len * 8,
                };
                assert_eq!(b_bit.bit(), (want >> 31) != 0, "bit len={len} pos={pos}");
                assert_eq!(b_bit.pos, pos + 1);
            }
        }
    }

    #[test]
    fn pow10_lut_matches_powf_bits() {
        let table = pow10_table();
        for exp in -300..=300 {
            let got = pow10_div20(table, exp);
            let want = 10f32.powf(exp as f32 / 20.0);
            assert_eq!(got.to_bits(), want.to_bits(), "exp={exp}");
        }
        for exp in [i32::MIN, -1000, 1000, i32::MAX] {
            let got = pow10_div20(table, exp);
            let want = 10f32.powf(exp as f32 / 20.0);
            assert_eq!(got.to_bits(), want.to_bits(), "extreme exp={exp}");
        }
    }

    #[test]
    fn read_frame_into_reuses_buffer_and_matches_bit_by_bit() {
        // Test aligned and every unaligned bit offset (0..8), crossing packet
        // boundaries and skipping another stream's packet.
        let mut rng = Noise(0xfedc_ba98_7654_3211);
        let mut data = rng.bytes(4 * PACKET_BYTES, 0);
        // Packet 2 has no frame starts (skip = 0); packet 3 starts the next frame.
        set_bits(&mut data, 2 * PACKET_BITS, 32, 0);
        set_bits(&mut data, 3 * PACKET_BITS, 32, 1 << 26);

        let mut buf = Vec::with_capacity(4096);
        let cap = buf.capacity();
        for shift in 0..8usize {
            // Packet 0 has 1 frame starting at `shift`, skipping packet 1.
            set_bits(&mut data, 0, 32, (1 << 26) | ((shift as u32) << 11) | 1);
            let start = HEADER_BITS + shift;
            // Crosses from packet 0 into packet 2 (skipping packet 1) and exercises
            // every start alignment (0..8) and tail length (0..8).
            let frame_bits = (PACKET_BITS - start) + 120 + 2 * shift;
            set_bits(&mut data, start, LENGTH_BITS, frame_bits as u32);
            let info = read_frame_into(&data, start, &mut buf).expect("valid frame");
            assert_eq!(info.bits, frame_bits);
            assert_eq!(info.start, start);
            assert_eq!(info.next, Some(3 * PACKET_BITS + HEADER_BITS));
            assert!(buf.capacity() >= cap);

            // Compare byte-for-byte with pure bit-by-bit Cursor::bit.
            let mut ref_cursor = Cursor {
                data: &data,
                pos: start,
            };
            let mut expected = Vec::with_capacity(frame_bits.div_ceil(8));
            for _ in 0..frame_bits / 8 {
                let mut byte = 0u8;
                for _ in 0..8 {
                    byte = (byte << 1) | (ref_cursor.bit().unwrap() as u8);
                }
                expected.push(byte);
            }
            let tail = frame_bits % 8;
            if tail != 0 {
                let mut byte = 0u8;
                for _ in 0..tail {
                    byte = (byte << 1) | (ref_cursor.bit().unwrap() as u8);
                }
                expected.push(byte << (8 - tail));
            }
            assert_eq!(buf, expected, "shift={shift}");
            let via_read_frame = read_frame(&data, start).unwrap();
            assert_eq!(via_read_frame.data, buf);
            assert_eq!(via_read_frame.next, info.next);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_butterfly_block_matches_scalar_bits() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for half in [4usize, 5, 7, 8, 13, 16, 32, 64, 128] {
            let vals = noise(half * 6, half as u64 * 97 + 13);
            let mut are_s: Vec<f64> = vals[0..half].iter().map(|&v| v as f64).collect();
            let mut aim_s: Vec<f64> = vals[half..2 * half].iter().map(|&v| v as f64).collect();
            let mut bre_s: Vec<f64> = vals[2 * half..3 * half].iter().map(|&v| v as f64).collect();
            let mut bim_s: Vec<f64> = vals[3 * half..4 * half].iter().map(|&v| v as f64).collect();
            let wr: Vec<f64> = vals[4 * half..5 * half].iter().map(|&v| v as f64).collect();
            let wi: Vec<f64> = vals[5 * half..6 * half].iter().map(|&v| v as f64).collect();

            let (mut are_v, mut aim_v, mut bre_v, mut bim_v) =
                (are_s.clone(), aim_s.clone(), bre_s.clone(), bim_s.clone());
            butterfly_block_scalar(&mut are_s, &mut aim_s, &mut bre_s, &mut bim_s, &wr, &wi);
            // SAFETY: AVX2 support was checked at the start of this test.
            unsafe {
                butterfly_block_avx2(&mut are_v, &mut aim_v, &mut bre_v, &mut bim_v, &wr, &wi);
            }
            let bits = |s: &[f64]| s.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&are_v), bits(&are_s), "are half={half}");
            assert_eq!(bits(&aim_v), bits(&aim_s), "aim half={half}");
            assert_eq!(bits(&bre_v), bits(&bre_s), "bre half={half}");
            assert_eq!(bits(&bim_v), bits(&bim_s), "bim half={half}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_window_overlap_matches_scalar_bits() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for n in [16usize, 26, 128, 256, 512] {
            let mut scalar = noise(n, n as u64 * 131 + 7);
            let mut avx2 = scalar.clone();
            let win = sine_window(n);
            let half = n / 2;
            let (lo_s, hi_s) = scalar.split_at_mut(half);
            let (wlo, whi) = win.split_at(half);
            window_overlap_scalar(lo_s, hi_s, wlo, whi, half);
            let (lo_v, hi_v) = avx2.split_at_mut(half);
            // SAFETY: AVX2 support checked above; all slices have length `half`.
            unsafe {
                window_overlap_avx2(lo_v, hi_v, wlo, whi, half);
            }
            let s_bits: Vec<u32> = scalar.iter().map(|v| v.to_bits()).collect();
            let v_bits: Vec<u32> = avx2.iter().map(|v| v.to_bits()).collect();
            assert_eq!(v_bits, s_bits, "window_overlap n={n}");
        }
    }

    #[test]
    fn pcm_conversion_matches_scalar_to_i16() {
        let mut samples = vec![
            0.0f32,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(0x3EFF_FFFF) / 32768.0,
            -f32::from_bits(0x3EFF_FFFF) / 32768.0,
            0.5 / 32768.0,
            -0.5 / 32768.0,
            f32::from_bits(0x3FBF_FFFF) / 32768.0,
            -f32::from_bits(0x3FBF_FFFF) / 32768.0,
            1.5 / 32768.0,
            -1.5 / 32768.0,
            2.5 / 32768.0,
            -2.5 / 32768.0,
            32766.5 / 32768.0,
            -32766.5 / 32768.0,
            32767.0 / 32768.0,
            32767.498 / 32768.0,
            32767.5 / 32768.0,
            -32767.5 / 32768.0,
            -1.0,
            1.0,
            -1.0001,
            1.0001,
            1e10,
            -1e10,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
        ];
        samples.extend(noise(512, 0xfeed_face));
        let want_mono: Vec<i16> = samples.iter().map(|&v| to_i16(v)).collect();
        let mut got_mono = Vec::new();
        append_pcm_mono(&samples, &mut got_mono);
        assert_eq!(got_mono, want_mono);

        let right: Vec<f32> = samples.iter().copied().rev().collect();
        let mut want_stereo = Vec::with_capacity(samples.len() * 2);
        for (&l, &r) in samples.iter().zip(&right) {
            want_stereo.push(to_i16(l));
            want_stereo.push(to_i16(r));
        }
        let mut got_stereo = Vec::new();
        append_pcm_stereo(&samples, &right, &mut got_stereo);
        assert_eq!(got_stereo, want_stereo);
    }
}
