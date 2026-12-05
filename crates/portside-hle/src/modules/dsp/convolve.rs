//! The DSP's convolution, computed on the CPU.
//!
//! The title hands over each impulse response already in the coprocessor's
//! layout. Read from the responses the retail title passes to `XDspActivate`
//! (every block below checked against its neighbours): blocks of 2048 floats, each
//! the unscaled 2048-point FFT of a 2048-sample window of the response that
//! starts one block (1024 samples) before that block's own 1024 samples
//! (window k covers samples (k-1)*1024 .. (k+1)*1024, zeros before 0). The
//! bins are interleaved re/im, 0 to 1023 in natural order; bin 0's imaginary
//! slot is 0 (the Nyquist bin is not kept). A last block that starts with
//! the word 0xFFFFACE1 holds the hardware's schedule and is not response data.
//!
//! With windows like that, an input block zero-padded to 2048 samples and
//! multiplied with window k gives, in the second half of the inverse FFT,
//! that block's part of the output k blocks later: each output block is the
//! second half of IFFT(sum over k of X[t-k] * H[k]) / 2048. How the hardware
//! scales its result is not known; `dsp::GAIN` makes up for it.
//!
//! Performance: uses a 1024-point complex FFT packed as a 2048-point real FFT
//! (2x fewer butterflies) with contiguous per-stage twiddles, runtime-dispatched
//! AVX2+FMA butterflies and partitioned MAC, silent-slot skipping, reusable
//! 32-byte-aligned scratch buffers, and a zero-gain fast path.

const N: usize = 2048;
const B: usize = 1024;
const HALF_B: usize = B / 2;
const TRAILER: u32 = 0xFFFF_ACE1;

#[repr(C, align(32))]
struct AlignedB([f32; B]);

impl AlignedB {
    fn boxed_zeroed() -> Box<Self> {
        Box::new(Self([0.0; B]))
    }
}

/// A 1024-point complex radix-2 FFT with contiguous per-stage twiddles and
/// 2048-point real-to-complex / complex-to-real pack/unpack tables.
struct Fft {
    rev: [u16; B],
    /// Stage `half = 4` (4 twiddles).
    tw4_re: [f32; 4],
    tw4_im_fwd: [f32; 4],
    tw4_im_inv: [f32; 4],
    /// Contiguous twiddles for stages `half = 8, 16, 32, 64, 128, 256, 512`
    /// (`8 + 16 + ... + 512 = 1016` floats; stage `half` sits at offset `half - 8`).
    tw_re: Vec<f32>,
    tw_im_fwd: Vec<f32>,
    tw_im_inv: Vec<f32>,
    /// 2048-point real pack/unpack twiddles: `W_2048^k = cos(-2*pi*k/2048) + i*sin(-2*pi*k/2048)`.
    real_cos: [f32; HALF_B],
    real_sin: [f32; HALF_B],
    avx2_fma: bool,
}

fn fft() -> &'static Fft {
    static FFT: std::sync::OnceLock<Fft> = std::sync::OnceLock::new();
    FFT.get_or_init(|| {
        let bits = B.trailing_zeros();
        let mut rev = [0u16; B];
        for (i, slot) in rev.iter_mut().enumerate() {
            *slot = (i.reverse_bits() >> (usize::BITS - bits)) as u16;
        }
        let mut tw4_re = [0.0f32; 4];
        let mut tw4_im_fwd = [0.0f32; 4];
        let mut tw4_im_inv = [0.0f32; 4];
        for k in 0..4 {
            let a = -2.0 * std::f64::consts::PI * k as f64 / 8.0;
            tw4_re[k] = a.cos() as f32;
            tw4_im_fwd[k] = a.sin() as f32;
            tw4_im_inv[k] = -tw4_im_fwd[k];
        }
        let mut tw_re = Vec::with_capacity(B - 8);
        let mut tw_im_fwd = Vec::with_capacity(B - 8);
        let mut tw_im_inv = Vec::with_capacity(B - 8);
        let mut half = 8usize;
        while half < B {
            let len = half * 2;
            for k in 0..half {
                let a = -2.0 * std::f64::consts::PI * k as f64 / len as f64;
                let s = a.sin() as f32;
                tw_re.push(a.cos() as f32);
                tw_im_fwd.push(s);
                tw_im_inv.push(-s);
            }
            half *= 2;
        }
        let mut real_cos = [0.0f32; HALF_B];
        let mut real_sin = [0.0f32; HALF_B];
        for k in 0..HALF_B {
            let a = -2.0 * std::f64::consts::PI * k as f64 / N as f64;
            real_cos[k] = a.cos() as f32;
            real_sin[k] = a.sin() as f32;
        }
        #[cfg(target_arch = "x86_64")]
        let avx2_fma =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2_fma = false;
        Fft {
            rev,
            tw4_re,
            tw4_im_fwd,
            tw4_im_inv,
            tw_re,
            tw_im_fwd,
            tw_im_inv,
            real_cos,
            real_sin,
            avx2_fma,
        }
    })
}

impl Fft {
    fn complex_1024(&self, re: &mut [f32; B], im: &mut [f32; B], inverse: bool, use_avx2: bool) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: caller ensures `use_avx2` is only true when AVX2 and FMA are detected.
            unsafe { self.complex_1024_avx2(re, im, inverse) };
            return;
        }
        let _ = use_avx2;
        self.complex_1024_scalar(re, im, inverse);
    }

    /// Bit-reversal + radix-2 stages `half = 1` (pure add/sub) and `half = 2` (multiply-free ±i).
    #[inline]
    fn stages_0_and_1(&self, re: &mut [f32; B], im: &mut [f32; B], inverse: bool) {
        for i in 0..B {
            let j = self.rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        // Stage 0: len = 2, half = 1, W = (1, 0)
        for i in (0..B).step_by(2) {
            let (ar, br) = (re[i], re[i + 1]);
            let (ai, bi) = (im[i], im[i + 1]);
            re[i] = ar + br;
            re[i + 1] = ar - br;
            im[i] = ai + bi;
            im[i + 1] = ai - bi;
        }
        // Stage 1: len = 4, half = 2, W_0 = (1, 0), W_1 = (0, -1) fwd / (0, +1) inv
        if inverse {
            for i in (0..B).step_by(4) {
                let (ar0, br0) = (re[i], re[i + 2]);
                let (ai0, bi0) = (im[i], im[i + 2]);
                re[i] = ar0 + br0;
                re[i + 2] = ar0 - br0;
                im[i] = ai0 + bi0;
                im[i + 2] = ai0 - bi0;

                let (ar1, br1) = (re[i + 1], re[i + 3]);
                let (ai1, bi1) = (im[i + 1], im[i + 3]);
                // b * (+i) = (-bi1, +br1)
                re[i + 1] = ar1 - bi1;
                re[i + 3] = ar1 + bi1;
                im[i + 1] = ai1 + br1;
                im[i + 3] = ai1 - br1;
            }
        } else {
            for i in (0..B).step_by(4) {
                let (ar0, br0) = (re[i], re[i + 2]);
                let (ai0, bi0) = (im[i], im[i + 2]);
                re[i] = ar0 + br0;
                re[i + 2] = ar0 - br0;
                im[i] = ai0 + bi0;
                im[i + 2] = ai0 - bi0;

                let (ar1, br1) = (re[i + 1], re[i + 3]);
                let (ai1, bi1) = (im[i + 1], im[i + 3]);
                // b * (-i) = (+bi1, -br1)
                re[i + 1] = ar1 + bi1;
                re[i + 3] = ar1 - bi1;
                im[i + 1] = ai1 - br1;
                im[i + 3] = ai1 + br1;
            }
        }
    }

    fn complex_1024_scalar(&self, re: &mut [f32; B], im: &mut [f32; B], inverse: bool) {
        self.stages_0_and_1(re, im, inverse);
        let tw4_i = if inverse { &self.tw4_im_inv } else { &self.tw4_im_fwd };
        for start in (0..B).step_by(8) {
            for k in 0..4 {
                let (wr, wi) = (self.tw4_re[k], tw4_i[k]);
                let (a, b) = (start + k, start + k + 4);
                let (br, bi) = (re[b], im[b]);
                let tr = br * wr - bi * wi;
                let ti = br * wi + bi * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        let tw_im = if inverse { &self.tw_im_inv } else { &self.tw_im_fwd };
        let mut half = 8usize;
        while half < B {
            let len = half * 2;
            let off = half - 8;
            let tw_r = &self.tw_re[off..off + half];
            let tw_i = &tw_im[off..off + half];
            for start in (0..B).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = (tw_r[k], tw_i[k]);
                    let (a, b) = (start + k, start + k + half);
                    let (br, bi) = (re[b], im[b]);
                    let tr = br * wr - bi * wi;
                    let ti = br * wi + bi * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            half = len;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn complex_1024_avx2(&self, re: &mut [f32; B], im: &mut [f32; B], inverse: bool) {
        use std::arch::x86_64::*;

        self.stages_0_and_1(re, im, inverse);
        let re_p = re.as_mut_ptr();
        let im_p = im.as_mut_ptr();

        // Stage 2: half = 4 (4-wide SSE+FMA).
        let tw4_i = if inverse { &self.tw4_im_inv } else { &self.tw4_im_fwd };
        // SAFETY: `re`/`im` have length `B = 1024`; `tw4_re`/`tw4_i` have length 4.
        unsafe {
            let wr = _mm_loadu_ps(self.tw4_re.as_ptr());
            let wi = _mm_loadu_ps(tw4_i.as_ptr());
            let mut start = 0usize;
            while start < B {
                let ar = _mm_loadu_ps(re_p.add(start));
                let ai = _mm_loadu_ps(im_p.add(start));
                let br = _mm_loadu_ps(re_p.add(start + 4));
                let bi = _mm_loadu_ps(im_p.add(start + 4));
                let tr = _mm_fmsub_ps(br, wr, _mm_mul_ps(bi, wi));
                let ti = _mm_fmadd_ps(br, wi, _mm_mul_ps(bi, wr));
                _mm_storeu_ps(re_p.add(start), _mm_add_ps(ar, tr));
                _mm_storeu_ps(im_p.add(start), _mm_add_ps(ai, ti));
                _mm_storeu_ps(re_p.add(start + 4), _mm_sub_ps(ar, tr));
                _mm_storeu_ps(im_p.add(start + 4), _mm_sub_ps(ai, ti));
                start += 8;
            }
        }

        // Stages 3..9: half = 8..=512 (8-wide AVX2+FMA with contiguous twiddle loads).
        let tw_im = if inverse { &self.tw_im_inv } else { &self.tw_im_fwd };
        let mut half = 8usize;
        while half < B {
            let len = half * 2;
            let off = half - 8;
            // SAFETY: `tw_re`/`tw_im` hold `half` contiguous floats at `off` (a multiple of 8),
            // and `start + k + half + 8 <= B` for all iterations.
            unsafe {
                let tw_r = self.tw_re.as_ptr().add(off);
                let tw_i = tw_im.as_ptr().add(off);
                let mut start = 0usize;
                while start < B {
                    let mut k = 0usize;
                    while k < half {
                        let wr = _mm256_loadu_ps(tw_r.add(k));
                        let wi = _mm256_loadu_ps(tw_i.add(k));
                        let a = start + k;
                        let b = a + half;
                        let ar = _mm256_loadu_ps(re_p.add(a));
                        let ai = _mm256_loadu_ps(im_p.add(a));
                        let br = _mm256_loadu_ps(re_p.add(b));
                        let bi = _mm256_loadu_ps(im_p.add(b));
                        let tr = _mm256_fmsub_ps(br, wr, _mm256_mul_ps(bi, wi));
                        let ti = _mm256_fmadd_ps(br, wi, _mm256_mul_ps(bi, wr));
                        _mm256_storeu_ps(re_p.add(a), _mm256_add_ps(ar, tr));
                        _mm256_storeu_ps(im_p.add(a), _mm256_add_ps(ai, ti));
                        _mm256_storeu_ps(re_p.add(b), _mm256_sub_ps(ar, tr));
                        _mm256_storeu_ps(im_p.add(b), _mm256_sub_ps(ai, ti));
                        k += 8;
                    }
                    start += len;
                }
            }
            half = len;
        }
    }

    /// Unpacks the 1024-point complex spectrum `Z` of packed even/odd real samples in-place
    /// into the lower 1024 bins `X[0..1024]` of the 2048-point real FFT (`Im(X[0]) = 0`).
    fn unpack_real_forward(&self, re: &mut [f32; B], im: &mut [f32; B]) {
        let (zr0, zi0) = (re[0], im[0]);
        re[0] = zr0 + zi0;
        im[0] = 0.0;
        im[HALF_B] = -im[HALF_B];
        for k in 1..HALF_B {
            let m = B - k;
            let (zkr, zki) = (re[k], im[k]);
            let (zmr, zmi) = (re[m], im[m]);
            let er = 0.5 * (zkr + zmr);
            let ei = 0.5 * (zki - zmi);
            let or = 0.5 * (zki + zmi);
            let oi = 0.5 * (zmr - zkr);
            let (c, s) = (self.real_cos[k], self.real_sin[k]);
            let tr = c * or - s * oi;
            let ti = s * or + c * oi;
            re[k] = er + tr;
            im[k] = ei + ti;
            re[m] = er - tr;
            im[m] = ti - ei;
        }
    }

    /// 2048-point real FFT of `input[0..1024]` zero-padded with 1024 trailing zeros,
    /// writing lower 1024 bins into `(out_re, out_im)`.
    fn forward_real_half(
        &self,
        input: &[f32],
        out_re: &mut [f32; B],
        out_im: &mut [f32; B],
        use_avx2: bool,
    ) {
        let pairs = (input.len() / 2).min(HALF_B);
        for m in 0..pairs {
            let e = input[2 * m];
            let o = input[2 * m + 1];
            out_re[m] = if e.is_finite() { e } else { 0.0 };
            out_im[m] = if o.is_finite() { o } else { 0.0 };
        }
        out_re[pairs..B].fill(0.0);
        out_im[pairs..B].fill(0.0);
        if input.len() % 2 == 1 && pairs < HALF_B {
            let e = input[2 * pairs];
            out_re[pairs] = if e.is_finite() { e } else { 0.0 };
        }
        self.complex_1024(out_re, out_im, false, use_avx2);
        self.unpack_real_forward(out_re, out_im);
    }

    /// 2048-point real FFT of a full 2048-sample real window (used for test IR layout).
    #[cfg(test)]
    fn forward_real_full(&self, x: &[f32; N], out_re: &mut [f32; B], out_im: &mut [f32; B]) {
        for m in 0..B {
            out_re[m] = x[2 * m];
            out_im[m] = x[2 * m + 1];
        }
        self.complex_1024(out_re, out_im, false, self.avx2_fma);
        self.unpack_real_forward(out_re, out_im);
    }

    /// 2048-point inverse real FFT of Hermitian spectrum `(yr[0..1024], yi[0..1024])`
    /// (`Im(Y[0]) = 0`, Nyquist `Y[1024] = 0`), writing the second half `y[1024..2048] * scale`
    /// into `output`.
    fn inverse_real_second_half(
        &self,
        yr: &mut [f32; B],
        yi: &mut [f32; B],
        output: &mut [f32],
        scale: f32,
        use_avx2: bool,
    ) {
        // Pack Y[0..1024] into 2*Z[0..1024] so unscaled 1024-pt IFFT yields N * y[n] (scale = gain / N).
        let y0 = yr[0];
        yr[0] = y0;
        yi[0] = y0;
        yr[HALF_B] *= 2.0;
        yi[HALF_B] *= -2.0;
        for k in 1..HALF_B {
            let m = B - k;
            let (ykr, yki) = (yr[k], yi[k]);
            let (ymr, ymi) = (yr[m], yi[m]);
            let er = ykr + ymr;
            let ei = yki - ymi;
            let dr = ykr - ymr;
            let di = yki + ymi;
            let (c, s) = (self.real_cos[k], self.real_sin[k]);
            // W_N^{-k} = c - i*s
            let or = c * dr + s * di;
            let oi = c * di - s * dr;
            yr[k] = er - oi;
            yi[k] = ei + or;
            yr[m] = er + oi;
            yi[m] = or - ei;
        }
        self.complex_1024(yr, yi, true, use_avx2);
        for (pair, m) in output.chunks_exact_mut(2).zip(HALF_B..B) {
            pair[0] = yr[m] * scale;
            pair[1] = yi[m] * scale;
        }
        if output.len() < B && output.len() % 2 == 1 {
            let m = HALF_B + output.len() / 2;
            output[output.len() - 1] = yr[m] * scale;
        }
    }
}

#[inline]
fn mac_scalar(yr: &mut [f32; B], yi: &mut [f32; B], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32]) {
    for bin in 0..B {
        yr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
        yi[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mac_avx2(
    yr: &mut [f32; B],
    yi: &mut [f32; B],
    xr: &[f32],
    xi: &[f32],
    hr: &[f32],
    hi: &[f32],
) {
    use std::arch::x86_64::*;
    debug_assert!(xr.len() >= B && xi.len() >= B && hr.len() >= B && hi.len() >= B);
    let (yr_p, yi_p) = (yr.as_mut_ptr(), yi.as_mut_ptr());
    let (xr_p, xi_p, hr_p, hi_p) = (xr.as_ptr(), xi.as_ptr(), hr.as_ptr(), hi.as_ptr());
    // SAFETY: all slices hold `B = 1024` (a multiple of 8) floats.
    unsafe {
        let mut bin = 0usize;
        while bin < B {
            let yr_v = _mm256_loadu_ps(yr_p.add(bin));
            let yi_v = _mm256_loadu_ps(yi_p.add(bin));
            let xr_v = _mm256_loadu_ps(xr_p.add(bin));
            let xi_v = _mm256_loadu_ps(xi_p.add(bin));
            let hr_v = _mm256_loadu_ps(hr_p.add(bin));
            let hi_v = _mm256_loadu_ps(hi_p.add(bin));
            let yr_out = _mm256_fnmadd_ps(xi_v, hi_v, _mm256_fmadd_ps(xr_v, hr_v, yr_v));
            let yi_out = _mm256_fmadd_ps(xi_v, hr_v, _mm256_fmadd_ps(xr_v, hi_v, yi_v));
            _mm256_storeu_ps(yr_p.add(bin), yr_out);
            _mm256_storeu_ps(yi_p.add(bin), yi_out);
            bin += 8;
        }
    }
}

/// One mono convolution stream's state.
pub(super) struct Convolver {
    /// The response's windows: `parts` blocks of 1024 bins, split re/im.
    h_re: Vec<f32>,
    h_im: Vec<f32>,
    /// True for each IR partition containing any non-zero bin.
    h_nonzero: Vec<bool>,
    parts: usize,
    /// The last `parts` input spectra, a ring; `head` is the newest.
    x_re: Vec<f32>,
    x_im: Vec<f32>,
    /// True for each ring slot containing a non-silent input spectrum.
    x_nonzero: Vec<bool>,
    head: usize,
    /// Input blocks in a row that were silent: once the ring holds only
    /// silence, the output is silence without any arithmetic.
    quiet: usize,
    /// Reusable 32-byte-aligned scratch arrays (avoids zeroing 32 KiB on the stack per block).
    scratch_re: Box<AlignedB>,
    scratch_im: Box<AlignedB>,
    acc_re: Box<AlignedB>,
    acc_im: Box<AlignedB>,
}

impl Convolver {
    /// `None` when the response is not in the layout described above.
    pub(super) fn new(ir: &[f32]) -> Option<Self> {
        if ir.is_empty() || !ir.len().is_multiple_of(N) {
            return None;
        }
        let mut blocks = ir.len() / N;
        if ir[(blocks - 1) * N].to_bits() == TRAILER {
            blocks -= 1;
        }
        // trailing windows of zeros add nothing
        while blocks > 0 && ir[(blocks - 1) * N..blocks * N].iter().all(|&v| v == 0.0) {
            blocks -= 1;
        }
        let parts = blocks.max(1);
        let mut h_re = vec![0f32; parts * B];
        let mut h_im = vec![0f32; parts * B];
        let mut h_nonzero = vec![false; parts];
        for k in 0..blocks {
            let block = &ir[k * N..(k + 1) * N];
            let mut any = false;
            for bin in 0..B {
                let (r, i) = (block[2 * bin], block[2 * bin + 1]);
                // a non-finite value is not response data; leave it out
                let fr = if r.is_finite() { r } else { 0.0 };
                let fi = if i.is_finite() { i } else { 0.0 };
                h_re[k * B + bin] = fr;
                h_im[k * B + bin] = fi;
                any |= fr != 0.0 || fi != 0.0;
            }
            h_nonzero[k] = any;
        }
        Some(Self {
            h_re,
            h_im,
            h_nonzero,
            parts,
            x_re: vec![0f32; parts * B],
            x_im: vec![0f32; parts * B],
            x_nonzero: vec![false; parts],
            head: 0,
            quiet: usize::MAX,
            scratch_re: AlignedB::boxed_zeroed(),
            scratch_im: AlignedB::boxed_zeroed(),
            acc_re: AlignedB::boxed_zeroed(),
            acc_im: AlignedB::boxed_zeroed(),
        })
    }

    /// One block: 1024 input samples in, 1024 output samples out, times `gain`.
    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gain: f32) {
        self.process_with(input, output, gain, fft().avx2_fma);
    }

    fn process_with(&mut self, input: &[f32], output: &mut [f32], gain: f32, use_avx2: bool) {
        let silent = input.iter().all(|&v| v == 0.0 || !v.is_finite());
        self.quiet = if silent { self.quiet.saturating_add(1) } else { 0 };
        self.head = (self.head + 1) % self.parts;
        let slot = self.head * B;
        let f = fft();
        if silent {
            self.x_nonzero[self.head] = false;
            if self.quiet >= self.parts {
                output.fill(0.0);
                return;
            }
        } else {
            f.forward_real_half(input, &mut self.scratch_re.0, &mut self.scratch_im.0, use_avx2);
            self.x_re[slot..slot + B].copy_from_slice(&self.scratch_re.0);
            self.x_im[slot..slot + B].copy_from_slice(&self.scratch_im.0);
            self.x_nonzero[self.head] = true;
        }
        // Zero gain: input ring has been updated so future non-zero blocks keep the tail,
        // while skipping the entire frequency-domain MAC and inverse FFT.
        if gain == 0.0 {
            output.fill(0.0);
            return;
        }
        // sum over k of X[t-k] * H[k], skipping silent ring slots and zero IR partitions.
        self.acc_re.0.fill(0.0);
        self.acc_im.0.fill(0.0);
        let mut any = false;
        for k in 0..self.parts {
            if !self.h_nonzero[k] {
                continue;
            }
            let x_idx = (self.head + self.parts - k) % self.parts;
            if !self.x_nonzero[x_idx] {
                continue;
            }
            any = true;
            let x = x_idx * B;
            let h = k * B;
            let (xr, xi) = (&self.x_re[x..x + B], &self.x_im[x..x + B]);
            let (hr, hi) = (&self.h_re[h..h + B], &self.h_im[h..h + B]);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: `use_avx2` is only true when AVX2 and FMA are supported.
                unsafe { mac_avx2(&mut self.acc_re.0, &mut self.acc_im.0, xr, xi, hr, hi) };
                continue;
            }
            mac_scalar(&mut self.acc_re.0, &mut self.acc_im.0, xr, xi, hr, hi);
        }
        if !any {
            output.fill(0.0);
            return;
        }
        self.acc_im.0[0] = 0.0;
        let scale = gain / N as f32;
        f.inverse_real_second_half(&mut self.acc_re.0, &mut self.acc_im.0, output, scale, use_avx2);
    }
}

/// Builds a response in the hardware layout from time-domain samples, as
/// the title's responses were found to be laid out.
#[cfg(test)]
pub(super) fn layout(ir: &[f32]) -> Vec<f32> {
    // one window more than the response has blocks: its first half holds the last block
    let blocks = ir.len().div_ceil(B) + 1;
    let mut out = vec![0f32; (blocks + 1) * N];
    let mut re = [0f32; B];
    let mut im = [0f32; B];
    for k in 0..blocks {
        let mut win = [0f32; N];
        for (i, w) in win.iter_mut().enumerate() {
            let t = (k * B + i) as isize - B as isize;
            if t >= 0 && (t as usize) < ir.len() {
                *w = ir[t as usize];
            }
        }
        fft().forward_real_full(&win, &mut re, &mut im);
        for bin in 0..B {
            out[k * N + 2 * bin] = re[bin];
            out[k * N + 2 * bin + 1] = if bin == 0 { 0.0 } else { im[bin] };
        }
    }
    out[blocks * N] = f32::from_bits(TRAILER);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_direct_convolution_across_blocks() {
        let ir: Vec<f32> = (0..2500).map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0 * (-(i as f32) / 900.0).exp()).collect();
        let mut c = Convolver::new(&layout(&ir)).unwrap();
        let input: Vec<f32> = (0..B * 5).map(|i| ((i * 13 % 29) as f32 - 14.0) / 20.0).collect();
        let mut got = vec![0f32; B * 5];
        for (i, o) in input.chunks(B).zip(got.chunks_mut(B)) {
            c.process(i, o, 1.0);
        }
        for n in 0..B * 5 {
            let want: f32 = (0..=n).filter(|&m| n - m < ir.len()).map(|m| input[m] * ir[n - m]).sum();
            assert!((got[n] - want).abs() < 2e-3, "sample {n}: {} vs {want}", got[n]);
        }
    }

    #[test]
    fn avx2_matches_scalar_and_preserves_tail_across_zero_gain_and_silence() {
        let ir: Vec<f32> = (0..3000)
            .map(|i| ((i * 53 % 97) as f32 - 48.0) / 300.0 * (-(i as f32) / 700.0).exp())
            .collect();
        let hw_ir = layout(&ir);
        let mut c_avx = Convolver::new(&hw_ir).unwrap();
        let mut c_scalar = Convolver::new(&hw_ir).unwrap();
        let mut c_ref = Convolver::new(&hw_ir).unwrap();

        // Block 0: active, Block 1: silent, Block 2: active with gain=0, Block 3: active, Block 4: silent tail.
        let blocks: Vec<(Vec<f32>, f32)> = vec![
            ((0..B).map(|i| ((i * 17 % 31) as f32 - 15.0) / 20.0).collect(), 1.0),
            (vec![0.0; B], 1.0),
            ((0..B).map(|i| ((i * 11 % 23) as f32 - 11.0) / 16.0).collect(), 0.0),
            ((0..B).map(|i| ((i * 7 % 19) as f32 - 9.0) / 18.0).collect(), 0.75),
            (vec![0.0; B], 0.75),
        ];

        for (blk_idx, (inp, g)) in blocks.iter().enumerate() {
            let mut out_avx = vec![0f32; B];
            let mut out_scalar = vec![0f32; B];
            let mut out_ref = vec![0f32; B];
            c_avx.process_with(inp, &mut out_avx, *g, fft().avx2_fma);
            c_scalar.process_with(inp, &mut out_scalar, *g, false);
            c_ref.process_with(inp, &mut out_ref, 1.0, false);
            for i in 0..B {
                assert!(
                    (out_avx[i] - out_scalar[i]).abs() < 1e-4,
                    "block {blk_idx} sample {i}: avx={} vs scalar={}",
                    out_avx[i],
                    out_scalar[i]
                );
                let expected = out_ref[i] * *g;
                assert!(
                    (out_avx[i] - expected).abs() < 1e-4,
                    "block {blk_idx} sample {i}: got={} vs scaled ref={expected}",
                    out_avx[i]
                );
            }
        }
    }

    #[test]
    fn a_silent_ring_gives_silence() {
        let mut c = Convolver::new(&layout(&[1.0, 0.5])).unwrap();
        let mut out = vec![1f32; B];
        for _ in 0..4 {
            c.process(&[0.0; B], &mut out, 1.0);
        }
        assert!(out.iter().all(|&v| v == 0.0));
    }
}
