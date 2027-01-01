//! Dense matvec / matmul dispatch (float, int8 and tiled kernels, split-K).
use super::check_matmul;
use crate::*;

// Both single-input kernels cover four matrix rows per group. A 262,144-row
// vocabulary already exceeds Vulkan's guaranteed 65,535 workgroups along X.
fn matvec_windows(w_off: u64, x_off: u64, y_off: u64, k: u32, m: u32, stride: u32) -> impl Iterator<Item = ([u32; 7], u32)> {
    const ROWS: u32 = 4 * 65_535;
    (0..m).step_by(ROWS as usize).map(move |first| {
        let rows = (m - first).min(ROWS);
        let w = off_u32(w_off + u64::from(first) * u64::from(stride));
        let y = off_u32(y_off + u64::from(first));
        ([w, off_u32(x_off), y, k, rows, stride, 1], rows.div_ceil(4))
    })
}

impl<'a> Recorder<'a> {
    fn try_qmv_wg(
        &mut self,
        ty: WType,
        w: &Buffer,
        w_off: u64,
        x: &Buffer,
        x_off: u64,
        y: &Buffer,
        y_off: u64,
        k: u32,
        m: u32,
        batch: u32,
    ) -> bool {
        let pipe = match ty {
            WType::F32 if k.is_multiple_of(4) => &self.ctx.pipelines.qmv_f32_wg,
            WType::F16 if k.is_multiple_of(8) => &self.ctx.pipelines.qmv_f16_wg,
            WType::BF16 if k.is_multiple_of(8) => &self.ctx.pipelines.qmv_bf16_wg,
            _ => return false,
        };
        if k < 1024 || m > 512 || !w_off.is_multiple_of(16) || !x_off.is_multiple_of(4) {
            return false;
        }
        let mut t = 0u32;
        while t < batch {
            let nb = (batch - t).min(4);
            let pc = [
                off_u32(w_off),
                off_u32(x_off + t as u64 * k as u64),
                off_u32(y_off + t as u64 * m as u64),
                k,
                m,
                ty.row_bytes(k),
                nb,
            ];
            self.dispatch_raw(pipe, &[w.buf, x.buf, y.buf], bytemuck::cast_slice(&pc), m, 1, 1);
            t += nb;
        }
        true
    }

    pub fn qmv(&mut self, ty: WType, w: &Buffer, w_off: u64, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, k: u32, m: u32) {
        check_matmul(ty, w, w_off, x, x_off, y, y_off, k, m, 1);
        if self.qmv_int8(ty, w, w_off, x, x_off, y, y_off, k, m, 1) {
            return;
        }
        // Wide float matrices with few rows (Gemma 4 per_layer_model_proj, Inkling/Xing/Qwen4): one workgroup per row.
        if self.try_qmv_wg(ty, w, w_off, x, x_off, y, y_off, k, m, 1) {
            return;
        }
        // Use the same arithmetic as batch verification where the row layout permits it.
        if k.is_multiple_of(32) && (!matches!(ty, WType::BF16 | WType::F16 | WType::F32) || w_off.is_multiple_of(16)) {
            self.qmv_one_row(ty, w, w_off, x, x_off, y, y_off, k, m);
        } else {
            self.qmv_classic(ty, w, w_off, x, x_off, y, y_off, k, m);
        }
    }

    fn qmv_one_row(&mut self, ty: WType, w: &Buffer, w_off: u64, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, k: u32, m: u32) {
        let inputs = [w.buf, x.buf, y.buf, self.ctx.iq_buf];
        let pipeline = &self.ctx.pipelines.qmvm[qmmt_index(ty)];
        for (shape, groups) in matvec_windows(w_off, x_off, y_off, k, m, ty.row_bytes(k)) {
            self.dispatch_raw(pipeline, &inputs, bytemuck::cast_slice(&shape), groups, 1, 1);
        }
    }

    /// Single-token matvec with FP32 activations, independent of integer-dot settings.
    /// Plain floating-point weights can have odd widths or non-vector-aligned offsets.
    pub fn qmv_classic(&mut self, ty: WType, w: &Buffer, w_off: u64, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, k: u32, m: u32) {
        check_matmul(ty, w, w_off, x, x_off, y, y_off, k, m, 1);
        let pipeline = match ty {
            WType::F32 => &self.ctx.pipelines.qmv_f32,
            WType::F16 => &self.ctx.pipelines.qmv_f16,
            WType::BF16 => &self.ctx.pipelines.qmv_bf16,
            // All supported quantized blocks span a multiple of 32 values. The
            // one-row kernel reads packed weights directly and leaves X intact.
            _ => return self.qmv_one_row(ty, w, w_off, x, x_off, y, y_off, k, m),
        };
        for (shape, groups) in matvec_windows(w_off, x_off, y_off, k, m, ty.row_bytes(k)) {
            self.dispatch_raw(pipeline, &[w.buf, x.buf, y.buf], bytemuck::cast_slice(&shape[..6]), groups, 1, 1);
        }
    }

    /// Quantize `rows` activation rows of k floats (contiguous at x_off) to int8 blocks in the
    /// q8 scratch, or reuse the previous quantization of the same rows. Returns the scratch
    /// byte offset of the quantized words (scales follow at + rows * k), or None if unsupported.
    pub(crate) fn quantize_q8(&mut self, x: &Buffer, x_off: u64, k: u32, rows: u32) -> Option<u64> {
        self.quantize_q8_mode(x, x_off, k, rows, false)
    }

    /// `g256`: one scale per 256 values (quant_q8.comp -DGROUP256; k % 256 == 0). The cache
    /// key marks it with k's top bit so the two quantizations of one input never alias.
    pub(crate) fn quantize_q8_mode(&mut self, x: &Buffer, x_off: u64, k: u32, rows: u32, g256: bool) -> Option<u64> {
        let n = rows as u64 * k as u64;
        let bytes = (n + n / 2).next_multiple_of(256);
        if !self.mmq || !x_off.is_multiple_of(4) || !k.is_multiple_of(32) || bytes > Q8_SCRATCH_BYTES {
            return None;
        }
        let key = (x.buf, x_off, k | ((g256 as u32) << 31), rows);
        if let Some(q_off) = self.q8_cache_get(key) {
            return Some(q_off);
        }
        if self.q8_cursor + bytes > Q8_SCRATCH_BYTES {
            // Earlier matmuls may still read the region being reused.
            self.barrier();
            self.q8_cursor = 0;
        }
        let q_off = self.q8_cursor;
        self.q8_cursor += bytes;
        let n_blocks = off_u32(n / 32);
        let pc = [off_u32(x_off / 4), off_u32(q_off / 4), off_u32((q_off + n) / 16), n_blocks];
        let q8 = self.ctx.q8_scratch;
        let qp = if g256 {
            &self.ctx.pipelines.quant_q8_256
        } else {
            &self.ctx.pipelines.quant_q8
        };
        self.dispatch_raw(qp, &[x.buf, q8, q8], bytemuck::cast_slice(&pc), n_blocks.div_ceil(32), 1, 1);
        if self.defer_barriers {
            self.barrier();
        }
        Some(q_off)
    }

    /// Fused swiglu + int8 quantization of gate/up rows into the Q8 scratch. Output layout and
    /// cache key match `quantize_q8` on the swiglu output, registered under `act`'s key so a
    /// following `quantize_q8(act, ...)` hits the cache and skips re-quantizing. Returns None
    /// (nothing recorded) when fused quantization is off or the shapes do not fit.
    pub fn quantize_swiglu_q8(
        &mut self,
        gate: &Buffer,
        gate_off: u64,
        up: &Buffer,
        up_off: u64,
        act: &Buffer,
        act_off: u64,
        k: u32,
        rows: u32,
        down_ty: WType,
        require_min_batch: bool,
    ) -> Option<u64> {
        if !swiglu_fuse_enabled()
            || !self.mmq
            || !self.mmq_prefill
            || !gate_off.is_multiple_of(4)
            || !up_off.is_multiple_of(4)
            || !act_off.is_multiple_of(4)
            || !k.is_multiple_of(32)
            || qmmq_index(down_ty).is_none()
            || (require_min_batch && rows < self.ctx.qmmt_min)
            || (prefill_q256() && k.is_multiple_of(256))
        {
            return None;
        }
        let n = rows as u64 * k as u64;
        let bytes = (n + n / 2).next_multiple_of(256);
        if bytes > Q8_SCRATCH_BYTES {
            return None;
        }
        let key = (act.buf, act_off, k, rows);
        if let Some(q_off) = self.q8_cache_get(key) {
            return Some(q_off);
        }
        if self.q8_cursor + bytes > Q8_SCRATCH_BYTES {
            self.barrier();
            self.q8_cursor = 0;
        }
        let q_off = self.q8_cursor;
        self.q8_cursor += bytes;
        let n_blocks = off_u32(n / 32);
        let pc = [
            off_u32(gate_off / 4),
            off_u32(up_off / 4),
            off_u32(q_off / 4),
            off_u32((q_off + n) / 16),
            n_blocks,
        ];
        let q8 = self.ctx.q8_scratch;
        self.dispatch_raw(
            &self.ctx.pipelines.quant_swiglu_q8,
            &[gate.buf, up.buf, q8, q8],
            bytemuck::cast_slice(&pc),
            n_blocks.div_ceil(32),
            1,
            1,
        );
        if self.defer_barriers {
            self.barrier();
        }
        self.q8_cache_put((act.buf, act_off, k, rows, q_off));
        Some(q_off)
    }

    /// Pre-quantizes `rows` activation rows of `k` floats at `x_off` into the Q8 scratch and caches
    /// the entry so a subsequent `qmv_int8` / `qmv_id_batch` hits the cache without emitting a barrier.
    /// Does NOT emit a trailing barrier: the caller must synchronize before reading the quantized rows.
    pub fn prequantize_q8_deferred(&mut self, x: &Buffer, x_off: u64, k: u32, rows: u32) {
        if !qmv_int8_enabled() || !self.mmq || !x_off.is_multiple_of(4) || !k.is_multiple_of(32) {
            return;
        }
        let n = rows as u64 * k as u64;
        let bytes = (n + n / 2).next_multiple_of(256);
        if bytes > Q8_SCRATCH_BYTES {
            return;
        }
        let key = (x.buf, x_off, k, rows);
        if self.q8_cache_get(key).is_some() {
            return;
        }
        let mut saved = std::mem::take(&mut self.q8_cache);
        if self.q8_cursor + bytes > Q8_SCRATCH_BYTES {
            self.barrier();
            self.q8_cursor = 0;
            saved.clear();
        }
        let q_off = self.q8_cursor;
        self.q8_cursor += bytes;
        let n_blocks = off_u32(n / 32);
        let pc = [off_u32(x_off / 4), off_u32(q_off / 4), off_u32((q_off + n) / 16), n_blocks];
        let q8 = self.ctx.q8_scratch;
        self.dispatch_raw(
            &self.ctx.pipelines.quant_q8,
            &[x.buf, q8, q8],
            bytemuck::cast_slice(&pc),
            n_blocks.div_ceil(32),
            1,
            1,
        );
        self.q8_cache = saved;
        self.q8_cache_put((x.buf, x_off, k, rows, q_off));
    }

    /// Integer-dot matvec for 1..8 tokens (decode / MTP verify): activations quantized to int8
    /// blocks (shared with other matvecs on the same input), weights unpacked to int8.
    pub(crate) fn qmv_int8(
        &mut self,
        ty: WType,
        w: &Buffer,
        w_off: u64,
        x: &Buffer,
        x_off: u64,
        y: &Buffer,
        y_off: u64,
        k: u32,
        m: u32,
        batch: u32,
    ) -> bool {
        // Tiny matvecs (e.g. Xing's per-head absorbed projections, ~1500 per token) would pay an
        // activation-quantize dispatch and barrier each, serializing work that otherwise overlaps.
        // For Q8_0, narrow matrices (k < 4096, e.g. Inkling's dense layers) stay on the float
        // kernel; wide large Q8_0 matrices (k >= 4096 and >= 2M weights, e.g. Qwen4 hc_down
        // 260x8192) use int8 dot4 for both batch=1 and batch=2..8 (keeping decode/verify identical).
        if !qmv_int8_enabled() || (k as u64) * (m as u64) < (1 << 20) {
            return false;
        }
        if ty == WType::Q8_0 && ((k as u64) * (m as u64) < (2 << 20) || (k < 4096 && (k as u64) * (m as u64) < (32 << 20))) {
            return false;
        }
        // Q5_1 stays on float decode matvec (qmmq_q5_1 / qmmqg_q5_1 still run in prefill):
        // in Nemotron-H / Cascade-3 shared experts, an un-deferred quant_q8 barrier hurts decode overlap.
        if ty == WType::Q5_1 {
            return false;
        }
        self.qmv_int8_dispatch(ty, w, w_off, x, x_off, y, y_off, k, m, batch)
    }

    /// Most tokens that one int8 matvec takes.
    fn max_matvec_rows(&self, ty: WType) -> u32 {
        if self.row_tiles && qmvqr_index(ty).is_some() {
            16
        } else {
            8
        }
    }

    /// qmv_int8 without the size / format heuristics (also used directly by tests).
    pub(crate) fn qmv_int8_dispatch(
        &mut self,
        ty: WType,
        w: &Buffer,
        w_off: u64,
        x: &Buffer,
        x_off: u64,
        y: &Buffer,
        y_off: u64,
        k: u32,
        m: u32,
        batch: u32,
    ) -> bool {
        if m == 0 || batch == 0 {
            return true; // nothing to compute
        }
        let Some(qi) = qmmq_index(ty) else { return false };
        if batch == 0 || batch > self.max_matvec_rows(ty) || !w_off.is_multiple_of(4) {
            return false;
        }
        let Some(q_off) = self.quantize_q8(x, x_off, k, batch) else {
            return false;
        };
        let n = batch as u64 * k as u64;
        let pc = [
            off_u32(w_off),
            off_u32(q_off / 8),
            off_u32((q_off + n) / 16),
            off_u32(y_off),
            k,
            m,
            ty.row_bytes(k),
            batch,
        ];
        let q8 = self.ctx.q8_scratch;
        // Rows per workgroup (qmv_q8.comp RPW): 16 for formats with a shared-memory lookup table.
        let rpw = if matches!(
            ty,
            WType::IQ1S
                | WType::IQ1M
                | WType::IQ2XS
                | WType::IQ2XXS
                | WType::IQ2S
                | WType::IQ3XXS
                | WType::IQ3S
                | WType::IQ4NL
                | WType::IQ4XS
        ) {
            16
        } else {
            4
        };
        let single = match ty {
            WType::Q4K if w_off.is_multiple_of(16) => 0,
            WType::IQ3S => 1,
            WType::IQ3XXS => 2,
            WType::IQ2S => 3,
            _ => usize::MAX,
        };
        let pipes = &self.ctx.pipelines;
        let specialized = match batch {
            1 => pipes.single.get(single),
            // The narrower opt-in pair pipeline takes precedence at exactly two rows.
            2 if self.pair => pipes.pair.get(single),
            2..=4 if self.verify => pipes.verify.get(single),
            _ => None,
        };
        let pipeline = specialized.unwrap_or_else(|| match qmvqr_index(ty).filter(|_| batch > 1 && self.row_tiles) {
            Some(i) if batch > 8 => &pipes.qmvqr16[i],
            Some(i) => &pipes.qmvqr[i],
            None => &pipes.qmvq[qi],
        });
        self.dispatch_raw(
            pipeline,
            &[w.buf, q8, q8, y.buf, self.ctx.iq_buf],
            bytemuck::cast_slice(&pc),
            m.div_ceil(rpw),
            1,
            1,
        );
        self.q8_cache_put((x.buf, x_off, k, batch, q_off));
        true
    }

    /// Integer-dot prefill matmul: quantizes X to int8 blocks (reusing the previous
    /// quantization when the same X feeds consecutive matmuls), then runs qmm_q8.comp.
    /// Returns false when the format / shape is not supported.
    pub(crate) fn qmm_int8(
        &mut self,
        ty: WType,
        w: &Buffer,
        w_off: u64,
        x: &Buffer,
        x_off: u64,
        y: &Buffer,
        y_off: u64,
        k: u32,
        m: u32,
        batch: u32,
    ) -> bool {
        let Some(qi) = qmmq_index(ty) else { return false };
        if !w_off.is_multiple_of(4) {
            return false;
        }
        let g256 = prefill_q256() && k.is_multiple_of(256);
        let Some(q_off) = self.quantize_q8_mode(x, x_off, k, batch, g256) else {
            return false;
        };
        let pipe = if g256 {
            &self.ctx.pipelines.qmmq256[qi]
        } else {
            &self.ctx.pipelines.qmmq[qi]
        };
        let n = batch as u64 * k as u64;
        let q8 = self.ctx.q8_scratch;
        // Formats with a block minimum keep the smaller tile (`HAS_MIN` in qmm_q8.comp).
        let bn = if self.ctx.use_tn16 && !matches!(ty, WType::Q4K | WType::Q5K | WType::Q2K | WType::Q5_1) {
            QMMQ_BN
        } else {
            QMMT_BN
        };
        let (gx, gy) = (m.div_ceil(QMMT_BM), batch.div_ceil(bn));
        let kblocks = k / 32;
        // Small m (e.g. 48-row gate projections, 1024-row KV projections) gives too few
        // workgroups: split the K blocks across workgroup z and sum the partials.
        let target = crate::select::qmm_splitk_target(kblocks, self.ctx.is_amd_apu());
        let splits = if gx * gy < target {
            (target / (gx * gy)).min(kblocks / 32).min(32)
        } else {
            1
        };
        // Keep the ordinary split boundaries so the order of partial sums
        // stays the same when switching between kernels.
        // A short uncached suffix still pays for the entire weight stream.
        // The cooperative kernel masks partial tiles and duplicates the last
        // valid input for inactive lanes. Keep the 1..8 verify path unchanged.
        let (pipe, gy) = if self.coop && !g256 && batch > 8 {
            self.ctx
                .pipelines
                .coop
                .iter()
                .find(|(kind, _)| *kind == ty)
                .map_or((pipe, gy), |(_, p)| (p, batch.div_ceil(64)))
        } else {
            (pipe, gy)
        };
        let part = batch as u64 * m as u64 * 4;
        if splits >= 2 && part * splits as u64 <= self.ctx.attn_scratch_bytes {
            let bytes = part * splits as u64;
            if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
                self.barrier();
                self.scratch_cursor = 0;
            }
            let s_off = self.scratch_cursor;
            self.scratch_cursor += bytes;
            let kbchunk = kblocks.div_ceil(splits);
            let splits = kblocks.div_ceil(kbchunk);
            let scratch = self.ctx.attn_scratch;
            let pcs = [
                off_u32(w_off),
                off_u32(q_off / 16),
                off_u32((q_off + n) / 16),
                off_u32(s_off / 4),
                k,
                m,
                ty.row_bytes(k),
                batch,
                kbchunk,
                batch * m,
            ];
            self.dispatch_raw(
                pipe,
                &[w.buf, q8, q8, scratch, self.ctx.iq_buf],
                bytemuck::cast_slice(&pcs),
                gx,
                gy,
                splits,
            );
            self.dep_barrier();
            let nn = batch * m;
            let pcr = [off_u32(s_off / 4), off_u32(y_off), nn, splits];
            self.dispatch_raw(
                &self.ctx.pipelines.sum_splits,
                &[scratch, y.buf],
                bytemuck::cast_slice(&pcr),
                nn.div_ceil(256),
                1,
                1,
            );
        } else {
            let pc = [
                off_u32(w_off),
                off_u32(q_off / 16),
                off_u32((q_off + n) / 16),
                off_u32(y_off),
                k,
                m,
                ty.row_bytes(k),
                batch,
                kblocks,
                0,
            ];
            self.dispatch_raw(pipe, &[w.buf, q8, q8, y.buf, self.ctx.iq_buf], bytemuck::cast_slice(&pc), gx, gy, 1);
        }
        self.q8_cache_put((x.buf, x_off, k | ((g256 as u32) << 31), batch, q_off));
        true
    }

    pub fn qmm(&mut self, ty: WType, w: &Buffer, w_off: u64, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, k: u32, m: u32, batch: u32) {
        if m == 0 || batch == 0 {
            return;
        }
        if batch <= 1 {
            self.qmv(ty, w, w_off, x, x_off, y, y_off, k, m);
            return;
        }
        check_matmul(ty, w, w_off, x, x_off, y, y_off, k, m, batch);
        let pc = [off_u32(w_off), off_u32(x_off), off_u32(y_off), k, m, ty.row_bytes(k), batch];
        let gx = m.div_ceil(4);
        // Wide float matrices with few rows (Gemma 4 per_layer_model_proj, Inkling/Xing/Qwen4): one workgroup per row in chunks of 4.
        if batch < self.ctx.qmmt_min && self.try_qmv_wg(ty, w, w_off, x, x_off, y, y_off, k, m, batch) {
            return;
        }
        if batch <= self.max_matvec_rows(ty) && self.qmv_int8(ty, w, w_off, x, x_off, y, y_off, k, m, batch) {
            return;
        }
        // 9..31 tokens (short prompts, below the tiled-matmul threshold): int8 matvec in groups of
        // 8 tokens (one weight read per group) instead of the old 8-token float kernels.
        if batch > 8 && batch < self.ctx.qmmt_min && x_off.is_multiple_of(4) && self.qmv_int8(ty, w, w_off, x, x_off, y, y_off, k, m, 8) {
            let mut t = 8u32;
            while t < batch {
                let nb = (batch - t).min(8);
                let ok = self.qmv_int8(ty, w, w_off, x, x_off + (t * k) as u64, y, y_off + (t * m) as u64, k, m, nb);
                debug_assert!(ok, "int8 matvec accepted the first group but not a later one");
                t += nb;
            }
            return;
        }
        let qmvm_aligned = !matches!(ty, WType::BF16 | WType::F16 | WType::F32) || w_off.is_multiple_of(16);
        if batch > 8 && batch < self.ctx.qmmt_min && k.is_multiple_of(32) && qmvm_aligned {
            // 9..31 tokens the int8 path declined (Q8_0, small or float matrices): float
            // small-batch matvec in groups of 8 tokens (one weight read per group).
            let mut t = 0u32;
            while t < batch {
                let nb = (batch - t).min(8);
                let pcg = [
                    off_u32(w_off),
                    off_u32(x_off) + t * k,
                    off_u32(y_off) + t * m,
                    k,
                    m,
                    ty.row_bytes(k),
                    nb,
                ];
                let p = &self.ctx.pipelines.qmvm[qmmt_index(ty)];
                self.dispatch_raw(p, &[w.buf, x.buf, y.buf, self.ctx.iq_buf], bytemuck::cast_slice(&pcg), gx, 1, 1);
                t += nb;
            }
            return;
        }
        if batch <= 8 && k.is_multiple_of(32) && qmvm_aligned {
            // Small batch: one weight read for all tokens.
            let p = &self.ctx.pipelines.qmvm[qmmt_index(ty)];
            self.dispatch_raw(p, &[w.buf, x.buf, y.buf, self.ctx.iq_buf], bytemuck::cast_slice(&pc), gx, 1, 1);
            return;
        }
        if batch >= self.ctx.qmmt_min && k.is_multiple_of(32) {
            if self.mmq_prefill && self.qmm_int8(ty, w, w_off, x, x_off, y, y_off, k, m, batch) {
                return;
            }
            let p = &self.ctx.pipelines.qmmt[qmmt_index(ty)];
            let (gx, gy) = (m.div_ceil(QMMT_BM), batch.div_ceil(QMMT_BN));
            // Small m with large k (e.g. 24-row hyper-connection / router weights) gives only a
            // few workgroups: split K across workgroup z and sum the partials.
            let splits = if gx * gy < 40 { (160 / (gx * gy)).min(k / 512).min(32) } else { 1 };
            let part = batch as u64 * m as u64 * 4;
            if splits >= 2 && self.scratch_cursor.is_multiple_of(4) && part * splits as u64 <= self.ctx.attn_scratch_bytes {
                let bytes = part * splits as u64;
                if self.scratch_cursor + bytes > self.ctx.attn_scratch_bytes {
                    self.barrier();
                    self.scratch_cursor = 0;
                }
                let s_off = self.scratch_cursor;
                self.scratch_cursor += bytes;
                let kchunk = k.div_ceil(splits).next_multiple_of(32);
                let splits = k.div_ceil(kchunk);
                let scratch = self.ctx.attn_scratch;
                let pcs = [
                    off_u32(w_off),
                    off_u32(x_off),
                    off_u32(s_off / 4),
                    k,
                    m,
                    ty.row_bytes(k),
                    batch,
                    kchunk,
                    batch * m,
                ];
                self.dispatch_raw(
                    p,
                    &[w.buf, x.buf, scratch, self.ctx.iq_buf],
                    bytemuck::cast_slice(&pcs),
                    gx,
                    gy,
                    splits,
                );
                self.dep_barrier();
                let n = batch * m;
                let pcr = [off_u32(s_off / 4), off_u32(y_off), n, splits];
                self.dispatch_raw(
                    &self.ctx.pipelines.sum_splits,
                    &[scratch, y.buf],
                    bytemuck::cast_slice(&pcr),
                    n.div_ceil(256),
                    1,
                    1,
                );
                return;
            }
            let pc = [off_u32(w_off), off_u32(x_off), off_u32(y_off), k, m, ty.row_bytes(k), batch, k, 0];
            self.dispatch_raw(p, &[w.buf, x.buf, y.buf, self.ctx.iq_buf], bytemuck::cast_slice(&pc), gx, gy, 1);
            return;
        }
        // Only k not a multiple of 32 (float weights) gets here: one matvec per token. That is `batch` dispatches per
        // matmul: thousands of them in one command buffer hung the GPU in the Qwen3-VL 8B vision encoder (4304-wide
        // FFN), which now pads such widths instead. Say so once if it happens again.
        if batch > 64 {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                eprintln!("raptor: matmul with k={k} (not a multiple of 32) over {batch} rows runs one matvec per row; pad the weights");
            });
        }
        for b in 0..batch {
            self.qmv(ty, w, w_off, x, x_off + (b * k) as u64, y, y_off + (b * m) as u64, k, m);
        }
    }
}

#[test]
fn matvec_windows_preserve_offsets_across_the_dispatch_limit() {
    let stride = WType::IQ2XS.row_bytes(256);
    let first = 262_140;
    for tail in [0, 1, 4, 5] {
        let mut windows = matvec_windows(37, 11, 19, 256, first + tail, stride);
        assert_eq!(windows.next(), Some(([37, 11, 19, 256, first, stride, 1], 65_535)));
        if tail != 0 {
            let shape = [37 + first * stride, 11, 19 + first, 256, tail, stride, 1];
            assert_eq!(windows.next(), Some((shape, tail.div_ceil(4))));
        }
        assert_eq!(windows.next(), None);
    }
}
