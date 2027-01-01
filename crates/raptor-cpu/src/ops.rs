//! CPU transforms, recurrent state updates and paged attention.
pub const PAGE: usize = 16;

#[cfg(feature = "blood")]
mod native {
    use raptor_blood::checked;

    unsafe extern "C" {
        fn raptor_cpu_rms(x: *const f32, n: usize, w: *const f32, nw: usize, eps: f32, out: *mut f32, len: usize) -> bool;
        fn raptor_cpu_head_rms(x: *mut f32, n: usize, w: *const f32, width: usize, eps: f32) -> bool;
        fn raptor_cpu_hadamard(x: *mut f32, n: usize, signs: *const f32, count: usize, block: usize, inverse: bool) -> bool;
    }

    // Each pointer and count comes from one live slice. Blood checks dimensions
    // before modifying the exclusive output borrow.
    pub fn residual(x: &[f32], gain: &[f32], eps: f32, out: &mut [f32]) {
        assert!(checked(unsafe {
            raptor_cpu_rms(x.as_ptr(), x.len(), gain.as_ptr(), gain.len(), eps, out.as_mut_ptr(), out.len())
        }));
    }

    pub fn heads(data: &mut [f32], gain: &[f32], eps: f32) {
        assert!(checked(unsafe {
            raptor_cpu_head_rms(data.as_mut_ptr(), data.len(), gain.as_ptr(), gain.len(), eps)
        }));
    }

    pub fn transform(data: &mut [f32], signs: &[f32], width: usize, inverse: bool) {
        assert!(checked(unsafe {
            raptor_cpu_hadamard(data.as_mut_ptr(), data.len(), signs.as_ptr(), signs.len(), width, inverse)
        }));
    }
}

#[cfg(not(feature = "blood"))]
mod native {
    pub fn residual(x: &[f32], gain: &[f32], eps: f32, out: &mut [f32]) {
        let (blocks, tail) = x.as_chunks::<8>();
        let mut lanes = [0.0f32; 8];
        for block in blocks {
            for (sum, value) in lanes.iter_mut().zip(block) {
                *sum += value * value;
            }
        }
        // Match the full-row SIMD reduction exactly, including odd lengths.
        let [a, b, c, d, e, f, g, h] = lanes;
        let pairs = (a + b) + (c + d) + (e + f) + (g + h);
        let energy = tail.iter().fold(pairs, |sum, value| sum + value * value);
        let inv = (energy / x.len() as f32 + eps).sqrt().recip();
        for (i, dest) in out.iter_mut().enumerate() {
            *dest = (x[i] * inv) * gain[i];
        }
    }

    pub fn heads(data: &mut [f32], gain: &[f32], eps: f32) {
        for row in data.chunks_exact_mut(gain.len()) {
            let squared = super::dot_f32_scalar(row, row);
            let inv = (squared / row.len() as f32 + eps).sqrt().recip();
            for (x, weight) in row.iter_mut().zip(gain) {
                *x = (*x * inv) * weight;
            }
        }
    }

    pub fn transform(data: &mut [f32], signs: &[f32], width: usize, inverse: bool) {
        let apply_signs = |values: &mut [f32]| {
            for (value, sign) in values.iter_mut().zip(signs) {
                *value *= sign;
            }
        };
        if !inverse {
            apply_signs(data);
        }
        for stage in 0..width.ilog2() {
            let stride = 1usize << stage;
            for pair in data.chunks_exact_mut(2 * stride) {
                let (left, right) = pair.split_at_mut(stride);
                for (a, b) in left.iter_mut().zip(right) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
        }
        let normalizer = (width as f32).sqrt().recip();
        for value in &mut *data {
            *value *= normalizer;
        }
        if inverse {
            apply_signs(data);
        }
    }
}

/// Scale by the RMS of the entire input, even for a partial output.
pub fn rms_norm(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let count = out.len().min(x.len()).min(w.len());
    if count > 0 {
        native::residual(x, w, eps, &mut out[..count]);
    }
}

pub fn rms_norm_heads(x: &mut [f32], w: &[f32], n_heads: usize, head_dim: usize, eps: f32) {
    if n_heads != 0 && head_dim != 0 {
        let n = n_heads.checked_mul(head_dim).expect("head dimensions overflow");
        native::heads(&mut x[..n], &w[..head_dim], eps);
    }
}

pub fn gated_rms_norm_heads(x: &[f32], w: &[f32], z: &[f32], out: &mut [f32], n_heads: usize, head_dim: usize, eps: f32) {
    let n = n_heads.checked_mul(head_dim).expect("head dimensions overflow");
    let out = &mut out[..n];
    out.copy_from_slice(&x[..n]);
    rms_norm_heads(out, w, n_heads, head_dim, eps);
    for (value, &gate) in out.iter_mut().zip(&z[..n]) {
        *value *= silu(gate);
    }
}

pub fn add(a: &mut [f32], b: &[f32]) {
    a.iter_mut().zip(b).for_each(|(lhs, rhs)| *lhs += rhs);
}

fn walsh(data: &mut [f32], signs: Option<&[f32]>, width: usize, inverse: bool) {
    assert!(
        width.is_power_of_two() && data.len().is_multiple_of(width),
        "fwht block_size must be a power of two dividing the length"
    );
    native::transform(data, signs.unwrap_or_default(), width, inverse);
}

pub fn fwht_inplace(x: &mut [f32], block_size: usize) {
    walsh(x, None, block_size, false);
}

pub fn hadamard_forward(x: &mut [f32], signs: Option<&[f32]>, block_size: usize) {
    walsh(x, signs, block_size, false);
}

pub fn hadamard_inverse(x: &mut [f32], signs: Option<&[f32]>, block_size: usize) {
    walsh(x, signs, block_size, true);
}

/// Transpose the repeat and key axes of a tiled DeltaNet value tensor.
pub fn gdn_v_tiled_to_grouped(src: &[f32], dst: &mut [f32], n_k_heads: usize, n_v_heads: usize, head_dim: usize) {
    let repeats = n_v_heads / n_k_heads;
    if repeats == 0 || head_dim == 0 {
        return;
    }
    let used = n_k_heads * repeats * head_dim;
    for (index, row) in dst[..used].chunks_exact_mut(head_dim).enumerate() {
        let from = (index % repeats * n_k_heads + index / repeats) * head_dim;
        row.copy_from_slice(&src[from..from + head_dim]);
    }
}

// Keep the host f32 transcendental implementations for exact activation rounding.
#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    (1.0 + (-x).exp()).recip()
}

#[inline]
fn gated(gate: &[f32], up: &[f32], out: &mut [f32], f: impl Fn(f32, f32) -> f32) {
    for ((&g, &u), target) in gate.iter().zip(up).zip(out) {
        *target = f(g, u);
    }
}

pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    gated(gate, up, out, |g, u| silu(g) * u);
}

pub fn swiglu_oai(gate: &[f32], up: &[f32], out: &mut [f32], alpha: f32, limit: f32) {
    gated(gate, up, out, |g, u| {
        let capped = g.min(limit);
        let denom = 1.0 + (-alpha * capped).exp();
        (capped / denom) * (u.clamp(-limit, limit) + 1.0)
    });
}

pub fn geglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    gated(gate, up, out, |g, u| {
        let cubic = 0.044715 * g * g * g;
        let activation = (0.797_884_6 * (g + cubic)).tanh();
        (0.5 * g) * (1.0 + activation) * u
    });
}

pub fn geglu_erf(gate: &[f32], up: &[f32], out: &mut [f32]) {
    gated(gate, up, out, |g, u| {
        // Abramowitz and Stegun 7.1.26, with the f32 Horner evaluation order.
        let z = g * std::f32::consts::FRAC_1_SQRT_2;
        let k = (1.0 + 0.3275911 * z.abs()).recip();
        let first = (1.061_405_4 * k - 1.453_152_1) * k + 1.421_413_8;
        let last = (first * k - 0.284_496_72) * k + 0.254_829_6;
        let erf = (1.0 - last * k * (-z * z).exp()).copysign(z);
        (0.5 * g) * (1.0 + erf) * u
    });
}

pub fn mul_head_sigmoid_inplace(x: &mut [f32], gate: &[f32], n_heads: usize, head_dim: usize) {
    if head_dim == 0 {
        return;
    }
    for (row, &g) in x[..n_heads * head_dim].chunks_exact_mut(head_dim).zip(&gate[..n_heads]) {
        let gain = sigmoid(g);
        for value in row {
            *value *= gain;
        }
    }
}

pub fn mul_sigmoid_inplace(x: &mut [f32], gate: &[f32]) {
    for (value, &g) in x.iter_mut().zip(gate) {
        *value *= sigmoid(g);
    }
}

/// Cache one tile of f32 angles at a time. This keeps arbitrary head sizes
/// allocation-free and advances the f64 frequency recurrence once per pair.
fn rotate(
    v: &mut [f32],
    heads: usize,
    stride: usize,
    rotary: usize,
    base: f32,
    adjacent: bool,
    magnitude: f32,
    angle: impl Fn(usize, f64) -> f64,
) {
    const TILE: usize = 128;
    let pairs = rotary / 2;
    if pairs == 0 || heads == 0 {
        return;
    }
    assert!(2 * pairs <= stride);
    let input = &mut v[..heads.checked_mul(stride).expect("rotary head dimensions overflow")];
    let ratio = (base as f64).powf(-2.0 / rotary as f64);
    let mut frequency = 1.0;
    let mut sin = [0.0; TILE];
    let mut cos = [0.0; TILE];
    for offset in (0..pairs).step_by(TILE) {
        let count = TILE.min(pairs - offset);
        for i in 0..count {
            let (s, c) = (angle(offset + i, frequency) as f32).sin_cos();
            sin[i] = s * magnitude;
            cos[i] = c * magnitude;
            frequency *= ratio;
        }
        for row in input.chunks_exact_mut(stride) {
            let rotate_pair = |i: usize, a: f32, b: f32| (a * cos[i] - b * sin[i], a * sin[i] + b * cos[i]);
            if adjacent {
                let (tile, _) = row[2 * offset..2 * (offset + count)].as_chunks_mut::<2>();
                for (i, [a, b]) in tile.iter_mut().enumerate() {
                    (*a, *b) = rotate_pair(i, *a, *b);
                }
            } else {
                let (a, b) = row.split_at_mut(pairs);
                let left = &mut a[offset..offset + count];
                let right = &mut b[offset..offset + count];
                for i in 0..count {
                    (left[i], right[i]) = rotate_pair(i, left[i], right[i]);
                }
            }
        }
    }
}

pub fn rope(v: &mut [f32], n_heads: usize, head_dim: usize, n_rot: usize, pos: usize, freq_base: f32, mode: u32) {
    rope_ext(v, None, n_heads, head_dim, n_rot, pos, freq_base, mode);
}

/// Mode zero pairs adjacent columns. Split-half modes also support a trailing
/// LongRoPE magnitude in the rotation factors.
pub fn rope_ext(
    v: &mut [f32],
    factors: Option<&[f32]>,
    n_heads: usize,
    head_dim: usize,
    n_rot: usize,
    pos: usize,
    freq_base: f32,
    mode: u32,
) {
    let magnitude = factors.and_then(|f| f.get(n_rot / 2)).copied().unwrap_or(1.0);
    rotate(v, n_heads, head_dim, n_rot, freq_base, mode == 0, magnitude, |i, rate| {
        let stretch = factors.map_or(1.0, |f| f64::from(f[i]).recip());
        pos as f64 * rate * stretch
    });
}

/// Interleave time, height and width positions until each section runs out.
/// The fourth coordinate supplies every remaining rotation pair.
pub fn rope_imrope(v: &mut [f32], n_heads: usize, head_dim: usize, n_rot: usize, pos: [i32; 4], sections: [usize; 4], freq_base: f32) {
    let period = sections.into_iter().sum::<usize>().max(1);
    rotate(v, n_heads, head_dim, n_rot, freq_base, false, 1.0, |i, rate| {
        let slot = i % period;
        let axis = slot % 3;
        let coordinate = if slot / 3 < sections[axis] { axis } else { 3 };
        f64::from(pos[coordinate]) * rate
    });
}

#[inline]
pub fn kv_index(page: usize, kv: usize, slot: usize, kv_dim: usize) -> usize {
    ((page * 2 + kv) * PAGE + slot) * kv_dim
}

/// The two-stream mixer alternates row and column normalization in log space.
fn stream_coefficients(mut ratios: [f32; 2], iterations: u32) -> [f32; 4] {
    let softplus = |x: f32| x.max(0.0) + (-x.abs()).exp().ln_1p();
    let transpose = |[x, y]: [f32; 2]| [softplus(-y) - softplus(-x), softplus(y) - softplus(x)];
    let mut columns = [0.0; 2];
    for _ in 0..iterations {
        columns = transpose(ratios);
        ratios = transpose(columns);
    }
    let [a, b] = columns;
    [sigmoid(a), sigmoid(b), sigmoid(-a), sigmoid(-b)]
}

pub fn two_stream_route(s: &[f32], w: &[f32], b: &[f32], iterations: u32, pre_scale: f32, x: &mut [f32]) -> [f32; 6] {
    let inv = (dot_f32_scalar(s, s) / s.len() as f32 + 1e-6).sqrt().recip();
    let width = x.len();
    let project = |i: usize| {
        let begin = i * width * 2;
        dot_f32_scalar(&w[begin..begin + 2 * width], s) * inv + b[i]
    };
    let gains = [0, 1, 2, 3].map(|i| sigmoid(project(i)));
    let [left, right] = [gains[0] * pre_scale, gains[1] * pre_scale];
    for (i, dst) in x.iter_mut().enumerate() {
        *dst = s[i] * left + s[i + width] * right;
    }
    let mut result = [2.0 * gains[2], 2.0 * gains[3], 1.0, 0.0, 0.0, 1.0];
    if b.len() >= 8 {
        let mix = stream_coefficients([project(4) - project(5), project(6) - project(7)], iterations);
        result[2..].copy_from_slice(&mix);
    }
    result
}

pub fn two_stream_merge(s: &mut [f32], out: &[f32], c: &[f32; 6]) {
    let [p, q, m00, m01, m10, m11] = *c;
    let (a, b) = s.split_at_mut(out.len());
    for (i, &y) in out.iter().take(b.len()).enumerate() {
        (a[i], b[i]) = (a[i] * m00 + b[i] * m01 + y * p, a[i] * m10 + b[i] * m11 + y * q);
    }
}

/// Writes one token's K and V into the paged cache slot of `pos`. `layer_off` is in f32 elements.
pub fn kv_write(k: &[f32], v: &[f32], kv: &mut [f32], layer_off: usize, page_table: &[u32], pos: usize, kv_dim: usize) {
    let page = page_table[pos / PAGE] as usize;
    let slot = pos % PAGE;
    let ko = layer_off + kv_index(page, 0, slot, kv_dim);
    let vo = layer_off + kv_index(page, 1, slot, kv_dim);
    kv[ko..ko + kv_dim].copy_from_slice(&k[..kv_dim]);
    kv[vo..vo + kv_dim].copy_from_slice(&v[..kv_dim]);
}

/// Single-token GQA attention over keys 0..=pos.
pub fn attention(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
) {
    attention_swa(q, kv, layer_off, page_table, out, n_heads, n_kv_heads, head_dim, pos, 0);
}

pub fn attention_swa(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    sliding_window: usize,
) {
    attention_swa_cap(
        q,
        kv,
        layer_off,
        page_table,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        pos,
        sliding_window,
        0.0,
    );
}

/// `attention_swa` with Gemma 2 attention-logit soft-capping: `cap * tanh(score / cap)` before the
/// softmax (`softcap == 0` disables it).
pub fn attention_swa_cap(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    sliding_window: usize,
    softcap: f32,
) {
    attention_swa_cap_vis(
        q,
        kv,
        layer_off,
        page_table,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        pos,
        0,
        sliding_window,
        softcap,
    );
}

/// `attention_swa_cap` for the query at `pos` when the keys up to `vis_end - 1` are visible even ahead of it (the
/// tokens of one image on Gemma 3 and Gemma 4 12B+ attend to each other in both directions); `vis_end <= pos + 1`
/// is plain causal attention.
#[allow(clippy::too_many_arguments)]
pub fn attention_swa_cap_vis(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    vis_end: usize,
    sliding_window: usize,
    softcap: f32,
) {
    attention_swa_cap_vis_sinks(
        q,
        kv,
        layer_off,
        page_table,
        out,
        n_heads,
        n_kv_heads,
        head_dim,
        pos,
        vis_end,
        sliding_window,
        softcap,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn attention_swa_cap_vis_sinks(
    q: &[f32],
    kv: &[f32],
    layer_off: usize,
    page_table: &[u32],
    out: &mut [f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    pos: usize,
    vis_end: usize,
    sliding_window: usize,
    softcap: f32,
    sinks: Option<&[f32]>,
) {
    let kv_dim = n_kv_heads * head_dim;
    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let t_start = if sliding_window > 0 && pos >= sliding_window {
        pos + 1 - sliding_window
    } else {
        0
    };
    // Keys ahead of the query (bidirectional image tokens) are visible below `vis_end`, whatever the window.
    let t_last = pos.max(vis_end.saturating_sub(1));
    let mut scores = vec![0f32; t_last + 1];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    for h in 0..n_heads {
        let kvh = h / group;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let mut mx = f32::NEG_INFINITY;
        for t in t_start..=t_last {
            let page = page_table[t / PAGE] as usize;
            let o = layer_off + kv_index(page, 0, t % PAGE, kv_dim) + kvh * head_dim;
            let kk = &kv[o..o + head_dim];
            #[cfg(target_arch = "x86_64")]
            let dot = if use_avx2 {
                unsafe { dot_f32_avx2(qh, kk) }
            } else {
                dot_f32_scalar(qh, kk)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let dot = dot_f32_scalar(qh, kk);
            let mut s = dot * scale;
            if softcap > 0.0 {
                s = softcap * (s / softcap).tanh();
            }
            scores[t] = s;
            mx = mx.max(s);
        }
        if let Some(sk) = sinks {
            mx = mx.max(sk[h]);
        }
        let mut sum = 0f32;
        for s in scores[t_start..=t_last].iter_mut() {
            *s = (*s - mx).exp();
            sum += *s;
        }
        if let Some(sk) = sinks {
            sum += (sk[h] - mx).exp();
        }
        let inv_sum = 1.0 / sum;
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        oh.fill(0.0);
        for t in t_start..=t_last {
            let page = page_table[t / PAGE] as usize;
            let o = layer_off + kv_index(page, 1, t % PAGE, kv_dim) + kvh * head_dim;
            let w = scores[t] * inv_sum;
            let vv = &kv[o..o + head_dim];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { axpy_f32_avx2(oh, vv, w) };
                continue;
            }
            axpy_f32_scalar(oh, vv, w);
        }
    }
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
fn axpy_f32_scalar(dst: &mut [f32], src: &[f32], w: f32) {
    for (o, &v) in dst.iter_mut().zip(src) {
        *o += w * v;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), acc1);
        i += 16;
    }
    if i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let mut total = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)));
    while i < n {
        total += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], w: f32) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vw = _mm256_set1_ps(w);
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(dp.add(i)));
        let d1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(sp.add(i + 8)), _mm256_loadu_ps(dp.add(i + 8)));
        _mm256_storeu_ps(dp.add(i), d0);
        _mm256_storeu_ps(dp.add(i + 8), d1);
        i += 16;
    }
    while i + 8 <= n {
        let d0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(sp.add(i)), _mm256_loadu_ps(dp.add(i)));
        _mm256_storeu_ps(dp.add(i), d0);
        i += 8;
    }
    while i < n {
        *dp.add(i) += w * *sp.add(i);
        i += 1;
    }
}

/// Shift a channel after consuming its ordered dot product. ShortConv adds
/// the current tap first, whereas the state-space convolution adds it last.
fn history_dot(history: &mut [f32], kernel: &[f32], sample: f32, initial: f32) -> f32 {
    let sum = history.iter().zip(kernel).fold(initial, |acc, (x, w)| acc + x * w);
    if !history.is_empty() {
        history.copy_within(1.., 0);
        *history.last_mut().unwrap() = sample;
    }
    sum
}

pub fn shortconv_step(bcx: &[f32], conv_w: &[f32], state: &mut [f32], out: &mut [f32], n_embd: usize, l_cache: usize) {
    let result = &mut out[..n_embd];
    let Some(delay) = l_cache.checked_sub(1) else {
        result.fill(0.0);
        return;
    };
    let (b, cx) = bcx.split_at(n_embd);
    let (c, input) = cx.split_at(n_embd);
    for (i, dst) in result.iter_mut().enumerate() {
        let sample = b[i] * input[i];
        let kernel = &conv_w[i * l_cache..][..l_cache];
        let history = &mut state[i * delay..][..delay];
        *dst = c[i] * history_dot(history, kernel, sample, sample * kernel[delay]);
    }
}

pub fn ssm_conv_silu(x: &[f32], conv_w: &[f32], state: &mut [f32], out: &mut [f32], channels: usize, k_conv: usize) {
    assert!(k_conv >= 2, "ssm_conv_silu needs k_conv >= 2");
    let delay = k_conv - 1;
    let history = state[..channels * delay].chunks_exact_mut(delay);
    let kernels = conv_w[..channels * k_conv].chunks_exact(k_conv);
    for ((samples, taps), (&input, dst)) in history.zip(kernels).zip(x[..channels].iter().zip(&mut out[..channels])) {
        let past = history_dot(samples, taps, input, 0.0);
        *dst = silu(past + input * taps[delay]);
    }
}

/// Apply the decayed rank-one update, then read each updated row with the
/// query. A tiled group of value heads shares one normalized key/query pair.
pub fn deltanet_step(
    qkv: &[f32],
    alpha: &[f32],
    beta: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    n_k_heads: usize,
    n_v_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    if n_v_heads == 0 || head_dim == 0 {
        return;
    }
    assert!(n_k_heads > 0);
    let (queries, kv) = qkv.split_at(n_k_heads * head_dim);
    let (keys, values) = kv.split_at(queries.len());
    let mut scratch = vec![0.0; 2 * head_dim];
    let (q, k) = scratch.split_at_mut(head_dim);
    let normalize = |src: &[f32], dst: &mut [f32], factor: f32| {
        let scale = (dot_f32_scalar(src, src) + eps).sqrt().recip() * factor;
        for (to, x) in dst.iter_mut().zip(src) {
            *to = x * scale;
        }
    };
    let query_gain = (head_dim as f32).sqrt().recip();
    for group in 0..n_k_heads.min(n_v_heads) {
        let start = group * head_dim;
        normalize(&queries[start..][..head_dim], q, query_gain);
        normalize(&keys[start..][..head_dim], k, 1.0);
        for head in (group..n_v_heads).step_by(n_k_heads) {
            let input = alpha[head] + dt_bias[head];
            let step = if input > 20.0 { input } else { (1.0 + input.exp()).ln() };
            let decay = (step * ssm_a[head]).exp();
            let rate = sigmoid(beta[head]);
            let start = head * head_dim;
            let matrix = &mut state[start * head_dim..][..head_dim * head_dim];
            for (offset, row) in matrix.chunks_exact_mut(head_dim).enumerate() {
                let mut prediction = 0.0;
                for (cell, key) in row.iter_mut().zip(k.iter()) {
                    *cell *= decay;
                    prediction += *cell * key;
                }
                let correction = (values[start + offset] - prediction) * rate;
                let mut readout = 0.0;
                for ((cell, key), query) in row.iter_mut().zip(k.iter()).zip(q.iter()) {
                    *cell += key * correction;
                    readout += *cell * query;
                }
                out[start + offset] = readout;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() <= 2e-6, "{a} vs {b}");
    }

    #[test]
    fn residual_tail_and_head_boundaries() {
        let values = [3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12.0];
        let mut out = [-1.0; 4];
        rms_norm(&values, &[1.0, 2.0], &mut out, 0.0);
        close(out[0], 9.0 / 13.0);
        close(out[1], 24.0 / 13.0);
        assert_eq!(out[2..], [-1.0; 2]);
        let mut x = [1.0, 1.0, -4.0, 4.0, 100.0];
        rms_norm_heads(&mut x, &[2.0, 3.0], 2, 2, 0.0);
        assert_eq!(x, [2.0, 3.0, -2.0, 3.0, 100.0]);
    }

    #[test]
    fn signed_transform_matches_sylvester_matrix() {
        for width in [1usize, 2, 4, 8, 16, 32, 64, 128, 256] {
            let input: Vec<_> = (0..2 * width).map(|i| (i % 9) as f32 - 4.0).collect();
            let signs: Vec<_> = (0..input.len()).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect();
            let mut y = input.clone();
            hadamard_forward(&mut y, Some(&signs), width);
            for (index, &actual) in y.iter().enumerate() {
                let row = index % width;
                let start = index - row;
                let sum: f32 = (0..width)
                    .map(|col| {
                        let value = input[start + col] * signs[start + col];
                        if (row & col).count_ones() % 2 == 0 {
                            value
                        } else {
                            -value
                        }
                    })
                    .sum();
                assert_eq!(actual, sum * (width as f32).sqrt().recip());
            }
            hadamard_inverse(&mut y, Some(&signs), width);
            for (actual, expected) in y.into_iter().zip(input) {
                close(actual, expected);
            }
        }
    }

    #[test]
    fn projections_cover_erf_tanh_and_clamping() {
        let x = [-1.0, 0.0, 1.0];
        let mut out = [0.0; 3];
        for (f, expected) in [
            (geglu as fn(&[f32], &[f32], &mut [f32]), 0.841192),
            (geglu_erf, 0.8413447),
            (swiglu, 0.7310586),
        ] {
            f(&x, &[1.0; 3], &mut out);
            close(out[0], expected - 1.0);
            assert_eq!(out[1], 0.0);
            close(out[2], expected);
        }
        swiglu_oai(&[-4.0, 4.0, 3.0], &[0.0, -3.0, 4.0], &mut out, 0.0, 1.0);
        assert_eq!(out, [-2.0, 0.0, 1.0]);
    }

    #[test]
    fn rotation_crosses_tiles_and_preserves_suffixes() {
        let mut factors = [2.0; 258];
        factors[257] = 1.25;
        let (sin, cos) = 1.5f32.sin_cos();
        for mode in [0, 1] {
            let mut x = [1.0; 516];
            rope_ext(&mut x, Some(&factors), 1, 516, 514, 3, 1.0, mode);
            for i in 0..257 {
                let (a, b) = if mode == 0 { (i * 2, i * 2 + 1) } else { (i, i + 257) };
                close(x[a], (cos - sin) * 1.25);
                close(x[b], (cos + sin) * 1.25);
            }
            assert_eq!(x[514..], [1.0, 1.0]);
        }
        let mut row = [1.0; 8];
        rope_imrope(&mut row, 1, 8, 8, [1, 2, -3, 0], [1; 4], 1.0);
        for (i, angle) in [1.0f32, 2.0, -3.0, 0.0].into_iter().enumerate() {
            let (s, c) = angle.sin_cos();
            close(row[i], c - s);
            close(row[i + 4], c + s);
        }
    }

    #[test]
    fn history_and_tiled_value_heads_advance_once_per_step() {
        let mut history = [1.0, 2.0];
        let mut y = [0.0; 2];
        shortconv_step(&[3.0, 2.0, 4.0], &[1.0, 2.0, 3.0], &mut history, &mut y, 1, 3);
        assert_eq!(history, [2.0, 12.0]);
        assert_eq!(y[0], 82.0);
        let mut state = [0.0; 2];
        let zeros = [0.0; 2];
        for expected in [[1.0, 2.0], [1.5, 3.0]] {
            deltanet_step(
                &[1.0, 1.0, 2.0, 4.0],
                &zeros,
                &zeros,
                &zeros,
                &zeros,
                &mut state,
                &mut y,
                1,
                2,
                1,
                0.0,
            );
            assert_eq!(state, expected);
            assert_eq!(y, expected);
        }
    }

    #[test]
    fn two_stream_identity_mix_and_balanced_route() {
        let mut streams = [1.0, 2.0, 3.0, 4.0];
        let mut x = [0.0; 2];
        let weights = [0.0; 32];
        let mix = two_stream_route(&streams, &weights, &[0.0; 4], 1, 1.0, &mut x);
        assert_eq!(x, [2.0, 3.0]);
        assert_eq!(mix, [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
        let balanced = two_stream_route(&streams, &weights, &[0.0; 8], 3, 1.0, &mut x);
        assert_eq!(balanced, [1.0, 1.0, 0.5, 0.5, 0.5, 0.5]);
        two_stream_merge(&mut streams, &x, &balanced);
        assert_eq!(streams, [4.0, 6.0, 4.0, 6.0]);
    }

    #[test]
    fn attention_single_key_returns_value() {
        let (nh, nkv, hd) = (4, 2, 4);
        let kv_dim = nkv * hd;
        let mut kv = vec![0f32; 2 * 2 * PAGE * kv_dim * 3];
        let k: Vec<f32> = (0..kv_dim).map(|i| i as f32).collect();
        let v: Vec<f32> = (0..kv_dim).map(|i| 10.0 + i as f32).collect();
        let pt = [2u32];
        kv_write(&k, &v, &mut kv, 0, &pt, 0, kv_dim);
        let q = vec![1.0f32; nh * hd];
        let mut out = vec![0f32; nh * hd];
        attention(&q, &kv, 0, &pt, &mut out, nh, nkv, hd, 0);
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            for d in 0..hd {
                assert!((out[h * hd + d] - v[kvh * hd + d]).abs() < 1e-6);
            }
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn rope_ext_bench() {
        let (nh, hd, n_rot) = (32usize, 128usize, 128usize);
        let mut v: Vec<f32> = (0..nh * hd).map(|i| (i as f32) * 0.001 - 1.0).collect();
        let iters = 100_000usize;
        let t0 = std::time::Instant::now();
        for pos in 0..iters {
            rope(&mut v, nh, hd, n_rot, pos & 4095, 1_000_000.0, 1);
        }
        std::hint::black_box(&v);
        let dt = t0.elapsed();
        println!(
            "rope_ext (32x128, {iters} iters): {:.3} us/call",
            dt.as_secs_f64() * 1e6 / iters as f64
        );
    }

    #[test]
    #[ignore = "benchmark"]
    fn attention_cpu_bench() {
        let (nh, nkv, hd, pos) = (32usize, 8usize, 128usize, 1023usize);
        let kv_dim = nkv * hd;
        let n_pages = (pos + 1).div_ceil(PAGE);
        let kv: Vec<f32> = (0..n_pages * 2 * PAGE * kv_dim)
            .map(|i| ((i.wrapping_mul(2654435761) >> 20) as f32 - 2048.0) * 1e-4)
            .collect();
        let pt: Vec<u32> = (0..n_pages as u32).collect();
        let q: Vec<f32> = (0..nh * hd).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let mut out = vec![0.0f32; nh * hd];
        let iters = 200;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            attention(&q, &kv, 0, &pt, &mut out, nh, nkv, hd, pos);
            std::hint::black_box(&out);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!("cpu attention (32q/8kv, hd=128, pos=1023): {ms:.3} ms/call");
    }
}
