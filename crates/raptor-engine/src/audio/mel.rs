//! Speech feature extraction at 16 kHz. Rust parallelizes independent
//! frames and supplies power spectra for the two model-specific plans.
use rayon::prelude::*;
#[cfg(test)]
use std::f32::consts::PI;
use std::sync::OnceLock;

const HOP: usize = 160;
const WIDTH: usize = 400;
const QWEN_BANDS: usize = 128;

type Complex = (f32, f32);

fn rotation(index: usize, period: usize) -> Complex {
    let angle = std::f64::consts::TAU * index as f64 / period as f64;
    (angle.cos() as f32, -(angle.sin() as f32))
}

#[inline]
fn rotate((x, y): Complex, (c, s): Complex) -> Complex {
    (x * c - y * s, x * s + y * c)
}

#[inline]
fn power((x, y): Complex) -> f32 {
    x * x + y * y
}

// Both transforms finish with the same radix-two stages on bit-reversed input.
fn butterflies(data: &mut [Complex], roots: &[Complex]) {
    debug_assert_eq!(roots.len() * 2, data.len());
    let mut distance = 1;
    while distance < data.len() {
        let stride = roots.len() / distance;
        for group in data.chunks_exact_mut(2 * distance) {
            let (upper, lower) = group.split_at_mut(distance);
            for (i, (a, b)) in upper.iter_mut().zip(lower).enumerate() {
                let (real, imag) = rotate(*b, roots[i * stride]);
                *b = (a.0 - real, a.1 - imag);
                *a = (a.0 + real, a.1 + imag);
            }
        }
        distance *= 2;
    }
}

struct Fft400Tables {
    harmonics: [[Complex; 25]; 12],
    mix: [Complex; 400],
    roots: [Complex; 8],
}

impl Fft400Tables {
    fn get() -> &'static Self {
        static TABLE: OnceLock<Fft400Tables> = OnceLock::new();
        TABLE.get_or_init(|| Self {
            harmonics: std::array::from_fn(|k| std::array::from_fn(|j| rotation((k + 1) * j, 25))),
            mix: std::array::from_fn(|i| rotation(i, 400)),
            roots: std::array::from_fn(|i| rotation(i, 16)),
        })
    }

    // Factor 400 = 25 x 16. Accumulate the sixteen strided real DFTs
    // together, reconstruct negative frequencies by conjugation, then
    // combine each harmonic with a short FFT.
    fn mag2(&self, frame: &[f32; WIDTH], spectrum: &mut [f32; 201]) {
        let mut partial = [[(0.0f32, 0.0f32); 16]; 13];
        for (j, chunk) in frame.chunks_exact(16).enumerate() {
            for (sum, &sample) in partial[0].iter_mut().zip(chunk) {
                sum.0 += sample;
            }
            for (row, kernel) in partial[1..].iter_mut().zip(&self.harmonics) {
                let (c, s) = kernel[j];
                for (sum, &sample) in row.iter_mut().zip(chunk) {
                    sum.0 += sample * c;
                    sum.1 += sample * s;
                }
            }
        }
        for k in 0..25 {
            let mut block = [(0.0, 0.0); 16];
            let row = &partial[k.min(25 - k)];
            for (j, &(x, mut y)) in row.iter().enumerate() {
                if k > 12 {
                    y = -y;
                }
                block[j.reverse_bits() >> (usize::BITS - 4)] = rotate((x, y), self.mix[k * j]);
            }
            butterflies(&mut block, &self.roots);
            for (slot, value) in spectrum[k..].iter_mut().step_by(25).zip(block) {
                *slot = power(value);
            }
        }
    }
}

fn spectrum512(frame: &[f32; WIDTH]) -> [f32; 257] {
    static ROOTS: OnceLock<[Complex; 256]> = OnceLock::new();
    let roots = ROOTS.get_or_init(|| std::array::from_fn(|i| rotation(i, 512)));
    let mut data = [(0.0, 0.0); 512];
    for (index, &sample) in frame.iter().enumerate() {
        let centered = index + (512 - WIDTH) / 2;
        data[centered.reverse_bits() >> (usize::BITS - 9)].0 = sample;
    }
    butterflies(&mut data, roots);
    std::array::from_fn(|k| power(data[k]))
}

struct Plan {
    nemo: bool,
    taps: [f32; WIDTH],
    weights: Vec<f32>,
    ranges: Vec<u64>,
}

impl Plan {
    fn new(bands: usize, nemo: bool) -> Self {
        let fft = if nemo { 512 } else { WIDTH };
        let mut plan = Self {
            nemo,
            taps: [0.0; WIDTH],
            weights: vec![0.0; bands * (fft / 2 + 1)],
            ranges: vec![0; bands * 2],
        };
        features::prepare(&mut plan, fft);
        plan
    }

    fn extract(&self, samples: &[f32], index: usize, row: &mut [f32]) {
        let mut frame = [0.0; WIDTH];
        features::frame(self, samples, index * HOP, &mut frame);
        if self.nemo {
            features::bands(self, &spectrum512(&frame), row);
        } else {
            let mut spectrum = [0.0; 201];
            Fft400Tables::get().mag2(&frame, &mut spectrum);
            features::bands(self, &spectrum, row);
        }
        // Use the host FFT's scalar math for both builds. Different C library
        // logarithms can change NeMo's variance for nearly silent bands.
        for value in row {
            *value = if self.nemo { value.ln() } else { value.log10() };
        }
    }
}

#[cfg(feature = "blood")]
mod features {
    use super::{Plan, WIDTH};
    unsafe extern "C" {
        fn raptor_audio_plan(fft: u64, taps: *mut f32, nt: usize, weights: *mut f32, nw: usize, ranges: *mut u64, nr: usize) -> bool;
        fn raptor_audio_frame(
            samples: *const f32,
            n: usize,
            center: u64,
            nemo: bool,
            taps: *const f32,
            nt: usize,
            out: *mut f32,
            no: usize,
        ) -> bool;
        fn raptor_audio_bands(
            power: *const f32,
            np: usize,
            weights: *const f32,
            nw: usize,
            ranges: *const u64,
            nr: usize,
            row: *mut f32,
            nm: usize,
        ) -> bool;
        fn raptor_audio_standardize(rows: *mut f32, len: usize, bands: u64) -> bool;
        fn raptor_audio_pack(rows: *const f32, len: usize, peak: f32, out: *mut f32, capacity: usize) -> bool;
    }

    // Each borrowed slice stays live for one call, output slices are exclusive.
    fn checked(success: bool) {
        assert!(raptor_blood::checked(success), "invalid audio feature shape");
    }

    pub(super) fn prepare(p: &mut Plan, fft: usize) {
        checked(unsafe {
            raptor_audio_plan(
                fft as u64,
                p.taps.as_mut_ptr(),
                WIDTH,
                p.weights.as_mut_ptr(),
                p.weights.len(),
                p.ranges.as_mut_ptr(),
                p.ranges.len(),
            )
        });
    }

    pub(super) fn frame(p: &Plan, x: &[f32], center: usize, out: &mut [f32; WIDTH]) {
        checked(unsafe {
            raptor_audio_frame(
                x.as_ptr(),
                x.len(),
                center as u64,
                p.nemo,
                p.taps.as_ptr(),
                WIDTH,
                out.as_mut_ptr(),
                WIDTH,
            )
        });
    }

    pub(super) fn bands(p: &Plan, power: &[f32], out: &mut [f32]) {
        checked(unsafe {
            raptor_audio_bands(
                power.as_ptr(),
                power.len(),
                p.weights.as_ptr(),
                p.weights.len(),
                p.ranges.as_ptr(),
                p.ranges.len(),
                out.as_mut_ptr(),
                out.len(),
            )
        });
    }

    pub(super) fn standardize(rows: &mut [f32], bands: usize) {
        checked(unsafe { raptor_audio_standardize(rows.as_mut_ptr(), rows.len(), bands as u64) });
    }

    pub(super) fn pack(rows: &[f32], peak: f32, out: &mut [f32]) {
        checked(unsafe { raptor_audio_pack(rows.as_ptr(), rows.len(), peak, out.as_mut_ptr(), out.len()) });
    }
}

#[cfg(not(feature = "blood"))]
mod features {
    use super::{Plan, QWEN_BANDS, WIDTH};

    pub(super) fn prepare(p: &mut Plan, fft: usize) {
        for (i, tap) in p.taps.iter_mut().enumerate() {
            *tap = if p.nemo {
                let phase = std::f64::consts::TAU * i as f64 / (WIDTH - 1) as f64;
                (0.5 - 0.5 * phase.cos()) as f32
            } else {
                let phase = std::f32::consts::TAU * i as f32 / WIDTH as f32;
                0.5 * (1.0 - phase.cos())
            };
        }
        let bins = fft / 2 + 1;
        let bands = p.ranges.len() / 2;
        let slope = 200.0 / 3.0;
        let knee = 1000.0 / slope;
        let log_step = 6.4f64.ln() / 27.0;
        let top = knee + 8.0f64.ln() / log_step;
        let edges: Vec<_> = (0..bands + 2)
            .map(|i| {
                let position = top * i as f64 / (bands + 1) as f64;
                if position < knee {
                    slope * position
                } else {
                    1000.0 * ((position - knee) * log_step).exp()
                }
            })
            .collect();
        for ((row, interval), edge) in p
            .weights
            .chunks_exact_mut(bins)
            .zip(p.ranges.chunks_exact_mut(2))
            .zip(edges.windows(3))
        {
            let norm = 2.0 / (edge[2] - edge[0]);
            for (k, weight) in row.iter_mut().enumerate() {
                let hz = k as f64 * 16000.0 / fft as f64;
                let up = (hz - edge[0]) / (edge[1] - edge[0]);
                let down = (edge[2] - hz) / (edge[2] - edge[1]);
                *weight = (norm * up.min(down).max(0.0)) as f32;
            }
            interval[0] = row.iter().position(|x| *x > 0.0).unwrap_or_default() as u64;
            interval[1] = row.iter().rposition(|x| *x > 0.0).map_or(0, |k| k as u64 + 1);
        }
    }

    pub(super) fn frame(p: &Plan, x: &[f32], center: usize, out: &mut [f32; WIDTH]) {
        for (i, dst) in out.iter_mut().enumerate() {
            let at = (center + i).checked_sub(WIDTH / 2);
            let sample = match at {
                Some(k) if k < x.len() => {
                    if p.nemo && k > 0 {
                        x[k] - 0.97 * x[k - 1]
                    } else {
                        x[k]
                    }
                }
                _ if p.nemo => 0.0,
                Some(k) => (2 * x.len()).checked_sub(k + 2).map_or(0.0, |j| x[j]),
                None => x.get(WIDTH / 2 - center - i).copied().unwrap_or_default(),
            };
            *dst = sample * p.taps[i];
        }
    }

    pub(super) fn bands(p: &Plan, power: &[f32], out: &mut [f32]) {
        let dense = !p.nemo && power.iter().any(|v| !v.is_finite());
        for ((value, weights), limits) in out
            .iter_mut()
            .zip(p.weights.chunks_exact(power.len()))
            .zip(p.ranges.chunks_exact(2))
        {
            let range = if dense {
                0..power.len()
            } else {
                limits[0] as usize..limits[1] as usize
            };
            let energy: f32 = range.map(|i| weights[i] * power[i]).sum();
            *value = if p.nemo { energy + 1.0 / 16777216.0 } else { energy.max(1e-10) };
        }
    }

    pub(super) fn standardize(rows: &mut [f32], bands: usize) {
        let count = (rows.len() / bands) as f64;
        for index in 0..bands {
            let mean = rows[index..].iter().step_by(bands).map(|&x| x as f64).sum::<f64>() / count;
            let variance = rows[index..]
                .iter()
                .step_by(bands)
                .map(|&x| {
                    let d = x as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / (count - 1.0).max(1.0);
            let inv = 1.0 / (variance.sqrt() + 1e-5);
            for x in rows[index..].iter_mut().step_by(bands) {
                *x = ((*x as f64 - mean) * inv) as f32;
            }
        }
    }

    pub(super) fn pack(rows: &[f32], peak: f32, out: &mut [f32]) {
        let stride = out.len() / QWEN_BANDS;
        for (band, target) in out.chunks_exact_mut(stride).enumerate() {
            for (dst, &x) in target.iter_mut().zip(rows[band..].iter().step_by(QWEN_BANDS)) {
                *dst = (x.max(peak - 8.0) + 4.0) / 4.0;
            }
        }
    }
}

// A nonempty Whisper recording includes the final centered frame.
fn whisper_frames(samples: &[f32]) -> usize {
    samples.len() / HOP + usize::from(!samples.is_empty())
}

pub(crate) fn log_mel_frames(samples: &[f32], n_mel: usize) -> Vec<Vec<f32>> {
    if samples.is_empty() {
        return Vec::new();
    }
    let plan = Plan::new(n_mel, false);
    (0..whisper_frames(samples))
        .into_par_iter()
        .map(|i| {
            let mut row = vec![0.0; n_mel];
            plan.extract(samples, i, &mut row);
            row
        })
        .collect()
}

fn recording(samples: &[f32], bands: usize, nemo: bool, frames: usize) -> Vec<f32> {
    let plan = Plan::new(bands, nemo);
    let mut rows = vec![0.0; frames * bands];
    rows.par_chunks_exact_mut(bands)
        .enumerate()
        .for_each(|(i, row)| plan.extract(samples, i, row));
    rows
}

/// Each Qwen block is 128 bands by at most 800 time steps, padded in hundreds.
pub fn compute_qwen3a_mel_windows(samples: &[f32]) -> Vec<(Vec<f32>, usize)> {
    if samples.is_empty() {
        return Vec::new();
    }
    let rows = recording(samples, QWEN_BANDS, false, whisper_frames(samples));
    let peak = rows.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    rows.chunks(QWEN_BANDS * 800)
        .map(|chunk| {
            let padded = (chunk.len() / QWEN_BANDS).div_ceil(100) * 100;
            let mut block = vec![0.0; QWEN_BANDS * padded];
            features::pack(chunk, peak, &mut block);
            (block, padded)
        })
        .collect()
}

pub(crate) fn nemo_log_mel(samples: &[f32], n_mel: usize) -> (Vec<f32>, usize) {
    let frames = samples.len() / HOP;
    if frames == 0 || n_mel == 0 {
        return (Vec::new(), 0);
    }
    let mut rows = recording(samples, n_mel, true, frames);
    features::standardize(&mut rows, n_mel);
    (rows, frames)
}

#[cfg(test)]
mod tests {
    #[test]
    fn model_features_for_impulses_at_and_between_frame_centers() {
        // Fixed 16 kHz reference clip includes both recording edges. These
        // values distinguish reflection, pre-emphasis, and window periodicity.
        let mut clip = [0.0f32; 641];
        for (index, value) in [
            (0, 1.0),
            (47, -0.5),
            (79, 0.125),
            (167, 0.375),
            (320, -0.75),
            (563, 0.25),
            (640, 0.625),
        ] {
            clip[index] = value;
        }
        let whisper = super::log_mel_frames(&clip, 80);
        let (nemo, count) = super::nemo_log_mel(&clip, 80);
        let qwen = super::compute_qwen3a_mel_windows(&clip);
        assert_eq!((whisper.len(), count, qwen.len(), qwen[0].1), (5, 4, 1, 100));
        let check = |actual: [f32; 4], expected: [f32; 4]| {
            for (value, target) in actual.into_iter().zip(expected) {
                assert!((value - target).abs() < 2e-5, "{value} differs from {target}");
            }
        };
        check(
            [whisper[0][0], whisper[1][40], whisper[3][10], whisper[4][79]],
            [-2.474008, -2.498353, -3.1538544, -1.9346769],
        );
        check(
            [nemo[0], nemo[120], nemo[170], nemo[319]],
            [-0.2913378, -0.17863007, 0.46599135, -1.3355637],
        );
        let block = &qwen[0].0;
        check(
            [block[0], block[4001], block[1003], block[12704]],
            [0.3057388, 0.43142742, 0.20470923, 0.5111475],
        );
    }

    #[test]
    fn silent_boundaries_and_partial_qwen_block() {
        assert!(super::log_mel_frames(&[], 80).is_empty());
        assert!(super::compute_qwen3a_mel_windows(&[]).is_empty());
        assert_eq!(super::nemo_log_mel(&[0.0; 159], 80).1, 0);
        assert_eq!(super::nemo_log_mel(&[0.0; 160], 80), (vec![0.0; 80], 1));
        let blocks = super::compute_qwen3a_mel_windows(&vec![0.0; 800 * super::HOP]);
        assert_eq!((blocks.len(), blocks[0].1, blocks[1].1), (2, 800, 100));
        for band in blocks[1].0.chunks_exact(100) {
            assert!((band[0] + 1.5).abs() < 1e-6);
            assert!(band[1..].iter().all(|&x| x == 0.0));
        }
    }

    #[test]
    fn wav_parser_and_mel_spectrogram_smoke() {
        // Synthesize 0.25s 440 Hz sine wave WAV (16 kHz, 16-bit mono PCM)
        let sr = 16000u32;
        let n = 4000usize;
        let data_bytes = (n * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..n {
            let s = ((2.0 * super::PI * 440.0 * i as f32 / sr as f32).sin() * 16000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
        }
        let samples = crate::audio::decode::parse_wav_mono_16k(&wav).unwrap();
        assert_eq!(samples.len(), n);
        let wins = super::compute_qwen3a_mel_windows(&samples);
        assert_eq!(wins.len(), 1);
        assert_eq!(wins[0].1, 100); // padded to 1 chunk of 100 frames
        assert_eq!(wins[0].0.len(), 128 * 100);
    }

    #[test]
    fn fft400_mag2_matches_dft() {
        let mut x = [0.0f32; 400];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.17).sin() + 0.4 * ((i as f32) * 0.61).cos();
        }
        let mut fast = [0.0f32; 201];
        super::Fft400Tables::get().mag2(&x, &mut fast);
        let mut max_rel = 0.0f32;
        for (k, &f) in fast.iter().enumerate() {
            let base = 2.0 * std::f64::consts::PI * k as f64 / 400.0;
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (n, &v) in x.iter().enumerate() {
                let a = base * n as f64;
                re += v as f64 * a.cos();
                im -= v as f64 * a.sin();
            }
            let r = (re * re + im * im) as f32;
            let rel = (f - r).abs() / r.max(1.0);
            max_rel = max_rel.max(rel);
        }
        assert!(max_rel < 1e-4, "fft400_mag2 max_rel={max_rel}");
    }

    #[test]
    #[ignore = "benchmark"]
    fn fft400_mag2_bench() {
        let mut x = [0.0f32; 400];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.17).sin();
        }
        let tbl = super::Fft400Tables::get();
        let frames = 3000usize;
        let mut mag2 = [0.0f32; 201];

        let t0 = std::time::Instant::now();
        for _ in 0..frames {
            tbl.mag2(&x, &mut mag2);
            std::hint::black_box(&mag2);
        }
        let dt_fft = t0.elapsed();

        let mut cos_t = vec![0f32; 201 * 400];
        let mut sin_t = vec![0f32; 201 * 400];
        let t1 = std::time::Instant::now();
        for k in 0..201 {
            let base = 2.0 * std::f32::consts::PI * k as f32 / 400.0;
            for n in 0..400 {
                let a = base * n as f32;
                cos_t[k * 400 + n] = a.cos();
                sin_t[k * 400 + n] = a.sin();
            }
        }
        for _ in 0..frames {
            for k in 0..201 {
                let (mut re, mut im) = (0f32, 0f32);
                let cb = &cos_t[k * 400..(k + 1) * 400];
                let sb = &sin_t[k * 400..(k + 1) * 400];
                for n in 0..400 {
                    re += x[n] * cb[n];
                    im -= x[n] * sb[n];
                }
                mag2[k] = re * re + im * im;
            }
            std::hint::black_box(&mag2);
        }
        let dt_dft = t1.elapsed();
        println!(
            "qwen3a 30s (3000 frames) STFT: dft={:.2} ms, fft400={:.2} ms ({:.1}x)",
            dt_dft.as_secs_f64() * 1e3,
            dt_fft.as_secs_f64() * 1e3,
            dt_dft.as_secs_f64() / dt_fft.as_secs_f64()
        );
    }
}
