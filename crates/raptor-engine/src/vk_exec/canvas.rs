//! Vulkan block diffusion. Activations cover the full canvas. Projection,
//! sampling and the weighted embedding reuse a bounded tile of scratch space.
use super::*;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct CanvasGrid {
    rows: u32,
    width: u32,
    vocab: u32,
    tile: u32,
    soft: u64,
    logits: u64,
    candidates: u64,
    result: u64,
}

impl CanvasGrid {
    #[cfg(feature = "blood")]
    fn plan(rows: usize, width: usize, vocab: usize, hidden: usize, scratch: usize) -> Option<Self> {
        unsafe extern "C" {
            fn raptor_canvas_grid(out: *mut CanvasGrid, rows: u64, width: u64, vocab: u64, hidden: u64, scratch: u64, list: u64) -> bool;
        }
        let mut grid = Self::default();
        let ok = unsafe {
            raptor_canvas_grid(
                &mut grid,
                rows as u64,
                width as u64,
                vocab as u64,
                hidden as u64,
                scratch as u64,
                raptor_vk::CANVAS_LIST.into(),
            )
        };
        raptor_blood::checked(ok).then_some(grid)
    }

    #[cfg(not(feature = "blood"))]
    fn plan(rows: usize, width: usize, vocab: usize, hidden: usize, scratch: usize) -> Option<Self> {
        if !(16..=256).contains(&rows) || !(1..=scratch).contains(&hidden) || width == 0 || vocab == 0 {
            return None;
        }
        let rows = u32::try_from(rows).ok()?;
        let width = u32::try_from(width).ok()?;
        let vocab = u32::try_from(vocab).ok()?;
        if width.div_ceil(256) > 65535 {
            return None;
        }
        let tile = rows.min(64);
        rows.checked_mul(u32::try_from(hidden).ok()?)?;
        let bytes = |a: u32, b: u32| Some(u64::from(a.checked_mul(b)?) * 4);
        Some(Self {
            rows,
            width,
            vocab,
            tile,
            soft: bytes(rows, width)?,
            logits: bytes(tile, vocab)?,
            candidates: bytes(tile * 2, raptor_vk::CANVAS_LIST)?,
            result: bytes(rows, 4)?,
        })
    }

    fn end(&self, step: &CanvasStep, capacity: usize) -> Option<u32> {
        #[cfg(feature = "blood")]
        {
            unsafe extern "C" {
                fn raptor_canvas_end(grid: *const CanvasGrid, tokens: *const u32, len: usize, pos: u64, temp: f32, capacity: u64) -> u32;
            }
            let end = raptor_blood::checked(unsafe {
                raptor_canvas_end(
                    self,
                    step.tokens.as_ptr(),
                    step.tokens.len(),
                    step.pos as u64,
                    step.temp,
                    capacity as u64,
                )
            });
            (end != 0).then_some(end)
        }
        #[cfg(not(feature = "blood"))]
        {
            if step.tokens.len() != self.rows as usize
                || step.tokens.len() > capacity
                || !step.temp.is_finite()
                || step.temp <= 0.0
                || !step.temp.recip().is_finite()
                || step.tokens.iter().any(|&id| id >= self.vocab)
            {
                return None;
            }
            u32::try_from(step.pos).ok()?.checked_add(self.rows)
        }
    }

    // The projection takes an offset in f32 elements. The sampler and
    // weighted embedding both address results by their absolute row.
    fn tiles(self) -> impl Iterator<Item = (u32, u32, u64)> {
        (0..self.rows).step_by(self.tile as usize).map(move |row| {
            let count = self.tile.min(self.rows - row);
            (row, count, u64::from(row) * u64::from(self.width))
        })
    }

    fn embedding_fits(&self, stride: Option<usize>, allocated: u64) -> bool {
        // embed.comp uses uint byte addresses and can read any vocabulary row.
        stride
            .and_then(|n| (n as u64).checked_mul(self.vocab.into()))
            .is_some_and(|n| n > 0 && n <= allocated && n <= u64::from(u32::MAX) + 1)
    }

    fn unpack(self, words: &[[u32; 4]]) -> Result<CanvasGuess, EngineError> {
        if words.len() != self.rows as usize {
            return Err(EngineError::Backend("incomplete diffusion result from the GPU".into()));
        }
        let mut guess = CanvasGuess::default();
        for &[best, drawn, bits, count] in words {
            let entropy = f32::from_bits(bits);
            if best >= self.vocab || drawn >= self.vocab || count > raptor_vk::CANVAS_LIST || !entropy.is_finite() || entropy < 0.0 {
                return Err(EngineError::Backend("invalid diffusion result from the GPU".into()));
            }
            guess.best.push(best);
            guess.drawn.push(drawn);
            guess.entropy.push(entropy);
        }
        Ok(guess)
    }
}

pub(super) struct Canvas {
    grid: CanvasGrid,
    norm: Buffer,
    ffn: [WeightBuf; 3],
    expected: Buffer,
    scores: Buffer,
    shortlist: Buffer,
    predictions: Buffer,
}

fn backend(error: raptor_vk::VkError) -> EngineError {
    EngineError::Backend(error.to_string())
}

impl Canvas {
    pub(super) fn load(ctx: &Arc<VkContext>, g: &GgufFile, cfg: &ModelConfig, len: usize, most_ff: usize) -> Result<Self, EngineError> {
        let [norm, gate, up, down] = crate::canvas::self_conditioning(g, cfg.n_embd)?;
        let grid = CanvasGrid::plan(len, cfg.n_embd, cfg.n_vocab, gate.n_rows(), most_ff)
            .ok_or_else(|| EngineError::Unsupported("canvas dimensions exceed Vulkan activation or addressing limits".into()))?;
        let weight = |tensor| upload_weight(ctx, g, tensor, None);
        let allocate = |bytes| ctx.create_device_buffer(bytes).map_err(backend);
        Ok(Self {
            grid,
            norm: upload_f32(ctx, g, &norm.name)?,
            ffn: [weight(gate)?, weight(up)?, weight(down)?],
            expected: allocate(grid.soft)?,
            scores: allocate(grid.logits)?,
            shortlist: allocate(grid.candidates)?,
            predictions: allocate(grid.result)?,
        })
    }

    fn prepare(&self, exec: &VkExec, step: &CanvasStep) -> Result<(), EngineError> {
        let CanvasGrid { rows, width, .. } = self.grid;
        let mut cmd = exec.ctx.try_begin().map_err(backend)?;
        cmd.set_defer_barriers(true);
        cmd.embed_batch(exec.embd.ty, &exec.embd.buf, step.tokens, &exec.x, 0, width);
        cmd.barrier();
        exec.maybe_inv_hadamard_embd(&mut cmd, rows);

        // The first pass has no feedback. On subsequent passes add the
        // projection of the previous expected embedding before RMS scaling.
        if !step.first {
            cmd.rms_norm_batch(&self.expected, 0, &self.norm, 0, &exec.xn, 0, width, exec.cfg.eps, rows);
            cmd.barrier();
            exec.record_ffn(&mut cmd, self.ffn.each_ref(), &exec.o, rows, true);
            cmd.add(&exec.x, 0, &exec.o, 0, rows * width);
            cmd.barrier();
        }
        cmd.rms_norm_batch(&exec.x, 0, &exec.ones, 0, &exec.x, 0, width, exec.cfg.eps, rows);
        cmd.finish_and_wait().map_err(backend)
    }

    fn project(&self, exec: &VkExec, step: &CanvasStep, mut cmd: Recorder<'_>) -> Result<CanvasGuess, EngineError> {
        let grid = self.grid;
        cmd.rms_norm_batch(&exec.x, 0, &exec.out_norm, 0, &exec.xn, 0, grid.width, exec.cfg.eps, grid.rows);
        cmd.barrier();
        for (row, count, offset) in grid.tiles() {
            exec.record_lm_head(&mut cmd, &exec.xn, offset, &self.scores, count, true);
            cmd.canvas_sample(
                [&self.scores, &self.predictions, &self.shortlist],
                grid.vocab,
                step.temp,
                step.seed,
                row,
                count,
            );
            cmd.barrier();
            cmd.embed_soft(
                exec.embd.ty,
                [&exec.embd.buf, &self.shortlist, &self.predictions, &self.expected],
                grid.width,
                exec.cfg.embd_scale,
                row,
                count,
            );
            cmd.barrier();
        }
        let mut data = vec![[0u32; 4]; grid.rows as usize];
        cmd.finish_and_read(&mut [(&self.predictions, 0, bytemuck::cast_slice_mut(&mut data))])
            .map_err(backend)?;
        grid.unpack(&data)
    }
}

fn pages_cover(end: u32, pages: usize, capacity: usize) -> bool {
    pages <= capacity && (end as usize).div_ceil(crate::seq_store::PAGE_TOKENS) <= pages
}

impl VkExec {
    fn diffusion_buffers(&self) -> Result<&Canvas, EngineError> {
        self.canvas
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("the model has no canvas".into()))
    }

    // This runs before uploading the page table or setting denoising flags.
    pub(super) fn canvas_end(&self, step: &CanvasStep, pages: usize) -> Result<u32, EngineError> {
        let grid = self.diffusion_buffers()?.grid;
        let end = grid
            .end(step, self.prefill_max)
            .ok_or_else(|| EngineError::Input("invalid diffusion canvas step or position".into()))?;
        if !pages_cover(end, pages, self.max_pages) {
            return Err(EngineError::Context("canvas exceeds the GPU page table".into()));
        }
        let output = self.output.as_ref().unwrap_or(&self.embd);
        let stride = self.embd.ty.ggml().row_bytes(grid.width as usize);
        if self.embd.k != grid.width
            || self.embd.m < grid.vocab
            || output.k != grid.width
            || output.m != grid.vocab
            || !grid.embedding_fits(stride, self.embd.buf.size())
        {
            return Err(EngineError::Unsupported(
                "canvas embedding or output table is outside Vulkan addressing limits".into(),
            ));
        }
        Ok(end)
    }

    pub(super) fn run_canvas(&mut self, step: &CanvasStep) -> Result<CanvasGuess, EngineError> {
        self.diffusion_buffers()?.prepare(self, step)?;
        let first = self.submit_layers(step.tokens, step.pos, 0)?;
        let mut cmd = self.ctx.try_begin().map_err(backend)?;
        cmd.set_defer_barriers(true);
        cmd.set_attn_softcap(self.cfg.attn_softcap);
        cmd.set_attn_vis_end(self.image_vis_end);
        cmd.set_attn_split(false);
        self.record_batch_layers(&mut cmd, step.tokens, step.pos, false, first..self.layers.len(), LastFfn::All)?;
        self.diffusion_buffers()?.project(self, step, cmd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_bound_shader_indices_and_storage() {
        for (rows, width, vocab, hidden, cap) in [
            (0, 1, 2, 1, 1),
            (257, 1, 2, 1, 1),
            (16, 0, 2, 1, 1),
            (16, 1, 0, 1, 1),
            (16, 1, 2, 3, 2),
            (16, usize::MAX, 2, 1, 1),
            (16, 1, usize::MAX, 1, 1),
            (256, 1, 2, usize::MAX, usize::MAX),
        ] {
            assert!(CanvasGrid::plan(rows, width, vocab, hidden, cap).is_none());
        }
        let plan = CanvasGrid::plan(256, 4096, 262144, 8192, 8192).unwrap();
        assert_eq!(
            (plan.soft, plan.logits, plan.candidates, plan.result),
            (4194304, 67108864, 1048576, 4096)
        );
    }

    #[test]
    fn storage_range_includes_the_last_addressable_byte() {
        let grid = CanvasGrid::plan(16, 4096, 262144, 512, 1024).unwrap();
        assert!(grid.embedding_fits(Some(16384), 1 << 32));
        assert!(!grid.embedding_fits(Some(16384), u64::from(u32::MAX)));
        assert!(!grid.embedding_fits(Some(16385), u64::MAX));
        assert!(!grid.embedding_fits(Some(usize::MAX), u64::MAX));
        assert!(!grid.embedding_fits(None, u64::MAX));
        assert!(pages_cover(32, 2, 2));
        assert!(!pages_cover(33, 2, 2));
        assert!(!pages_cover(32, 3, 2));
    }

    #[test]
    fn projection_tiles_cover_every_position_once() {
        for rows in 16..=256 {
            let grid = CanvasGrid::plan(rows, 1024, 32000, 512, 1024).unwrap();
            let mut at = 0;
            for (offset, count, source) in grid.tiles() {
                assert_eq!(offset, at);
                assert!((1..=64).contains(&count));
                assert_eq!(source, u64::from(at) * 1024);
                assert!(u64::from(count) * 32000 * 4 <= grid.logits);
                at += count;
            }
            assert_eq!(at, rows as u32);
        }
    }

    #[test]
    fn invalid_step_never_reaches_the_recorder() {
        let grid = CanvasGrid::plan(16, 128, 20, 32, 64).unwrap();
        let mut step = CanvasStep {
            tokens: &[19; 16],
            pos: 12,
            temp: 0.5,
            seed: 0,
            first: true,
        };
        assert_eq!(grid.end(&step, 16), Some(28));
        assert_eq!(grid.end(&step, 15), None);
        step.pos = u32::MAX as usize - 16;
        assert_eq!(grid.end(&step, 16), Some(u32::MAX));
        step.pos += 1;
        assert_eq!(grid.end(&step, 16), None);
        step.pos = 0;
        for invalid in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::from_bits(1)] {
            step.temp = invalid;
            assert_eq!(grid.end(&step, 16), None);
        }
        step.temp = 1.0;
        step.tokens = &[20; 16];
        assert_eq!(grid.end(&step, 16), None);
        step.tokens = &[1; 15];
        assert_eq!(grid.end(&step, 16), None);
    }

    #[test]
    fn readback_preserves_order_and_rejects_invalid_predictions() {
        let grid = CanvasGrid::plan(16, 128, 20, 32, 64).unwrap();
        let mut rows = [[7, 4, 0.5f32.to_bits(), 2]; 16];
        rows[15][0] = 3;
        assert!(grid.unpack(&rows[..15]).is_err());
        let result = grid.unpack(&rows).unwrap();
        assert_eq!((result.best[15], result.drawn[15], result.entropy[15]), (3, 4, 0.5));
        rows[1][2] = f32::NAN.to_bits();
        assert!(grid.unpack(&rows).is_err());
        rows[1] = [20, 0, 0, 0];
        assert!(grid.unpack(&rows).is_err());
    }
}
