//! Portable chunk schedule. Rebuild from live placement after any cache loan,
//! growth or slot swap. Only the recorder can access device buffers.
use super::{EngineError, GExp, GLayer, GMixer, VkContext};

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Layer {
    slots: usize,
    linear: bool,
    gpu: bool,
    host: bool,
    tiled: bool,
    stage: bool,
}

impl Layer {
    fn inspect(layer: &GLayer, ctx: &VkContext, rows: u32) -> Self {
        let linear = matches!(layer.mixer, GMixer::Linear { .. });
        let Some(e) = &layer.exp else {
            return Self {
                linear,
                ..Default::default()
            };
        };
        let types = [e.gate.ty, e.up.ty, e.down.ty];
        let tiled = types.iter().all(|&t| raptor_vk::has_tiled_qmm(t)) && e.gate.k.is_multiple_of(32) && e.down.k.is_multiple_of(32);
        Self {
            linear,
            gpu: true,
            host: e.in_gtt,
            tiled,
            slots: e.cache.as_ref().map_or(0, |c| c.slots as usize),
            // Avoid reading the environment in decode. Hardware capabilities
            // are irrelevant for chunks smaller than the host tile.
            stage: e.in_gtt && tiled && rows >= 32 && crate::expert_cache::copy_experts_first(ctx, rows, 160, &types),
        }
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct Chunk {
    pub rows: usize,
    pub used: usize,
    pub ids: usize,
    pub wide_ids: usize,
    pub split: usize,
    pub every: usize,
    pub multi: bool,
    pub verify: bool,
    pub replay: bool,
    pub logits: bool,
    pub collect: bool,
    pub overlap: bool,
    pub async_copy: bool,
    pub seed: bool,
}

pub(super) const LINEAR_SINGLE: u32 = 0;
pub(super) const LINEAR_ROWS: u32 = 1;
pub(super) const LINEAR_SNAPSHOT: u32 = 2;
pub(super) const LINEAR_REPLAY: u32 = 3;
pub(super) const FULL_SINGLE: u32 = 4;
pub(super) const FULL_ROWS: u32 = 5;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub(super) struct Pass {
    pub state: usize,
    pub mixer: u32,
    pub split: bool,
    pub ffn: bool,
    pub grouped: bool,
    pub stage: bool,
    pub cached: bool,
    pub fused: bool,
    pub overlap: bool,
    pub seed: bool,
}

#[cfg(feature = "blood")]
unsafe extern "C" {
    fn raptor_qwen_graph(c: &Chunk, layers: *const Layer, n: usize, passes: *mut Pass, len: usize, copies: *mut usize, cap: usize)
        -> usize;
    fn raptor_qwen_verify(rows: usize, capacity: usize, block: usize, logits: bool) -> u32;
}

pub(super) fn verify(rows: usize, capacity: usize, block: usize, logits: bool) -> u32 {
    #[cfg(feature = "blood")]
    {
        crate::blood::checked(unsafe { raptor_qwen_verify(rows, capacity, block, logits) })
    }
    #[cfg(not(feature = "blood"))]
    verify_ref(rows, capacity, block, logits)
}

#[cfg(any(not(feature = "blood"), test))]
fn verify_ref(rows: usize, capacity: usize, block: usize, logits: bool) -> u32 {
    match () {
        _ if capacity == 0 => 0,
        _ if (2..=capacity + 1).contains(&rows) => 1,
        _ if !logits && (capacity + 2..=block).contains(&rows) => 2,
        _ => 0,
    }
}

#[derive(Default)]
pub(super) struct Graph {
    inputs: Vec<Layer>,
    pub passes: Vec<Pass>,
    pub copies: Vec<usize>,
}

// Short grouped prompts normally read host experts in place. Queue at most
// two transfers before layer zero so the final host layers can stay local
// during generation. Never add work to an existing staging schedule.
fn stage_tail(inputs: &mut [Layer]) {
    if !inputs.iter().any(|l| l.stage) {
        for l in inputs.iter_mut().rev().filter(|l| l.host && l.gpu && l.tiled).take(2) {
            l.stage = true;
        }
    }
}

#[test]
fn stage_tail_preserves_existing_schedule() {
    let mut inputs = [Layer {
        host: true,
        gpu: true,
        tiled: true,
        ..Layer::default()
    }; 6];
    inputs[5].host = false;
    inputs[3].tiled = false;
    inputs[2].gpu = false;
    stage_tail(&mut inputs);
    assert_eq!(inputs.map(|l| l.stage), [false, true, false, false, true, false]);
    inputs[4].stage = false;
    stage_tail(&mut inputs);
    assert_eq!(inputs.map(|l| l.stage), [false, true, false, false, false, false]);
}

impl Graph {
    // The short tail following a recurrent snapshot can exceed four tokens.
    // It still leaves both full-layer buffers untouched.
    pub fn overwrites_stages(&self) -> bool {
        !self.copies.is_empty() || self.passes.iter().any(|pass| pass.stage)
    }

    pub fn prepare(&mut self, ctx: &VkContext, layers: &[GLayer], c: Chunk, retain: bool) -> Result<(), EngineError> {
        self.inputs.clear();
        self.inputs.extend(layers.iter().map(|l| Layer::inspect(l, ctx, c.rows as u32)));
        if retain && c.async_copy && !c.multi && !c.verify && c.rows >= 32 && std::env::var_os("RAPTOR_MOE_STAGE_MIN").is_none() {
            stage_tail(&mut self.inputs);
        }
        self.passes.resize(layers.len(), Pass::default());
        self.copies.resize(layers.len(), 0);
        let staged = compile(&c, &self.inputs, &mut self.passes, &mut self.copies);
        if staged > layers.len() {
            return Err(EngineError::Backend("invalid Qwen4 graph".into()));
        }
        self.copies.truncate(staged);
        Ok(())
    }
}

// One-token MTP uses the same cache lookup and shared-expert scheduling
// as the main model. Only single-row drafts run its routed expert layer.
pub(super) fn draft_pass(e: &GExp, used: usize) -> Pass {
    let c = Chunk {
        rows: 1,
        used,
        ids: crate::expert_cache::MAX_IDS,
        every: 1,
        logits: true,
        overlap: super::fill_overlap_enabled(),
        ..Default::default()
    };
    let l = Layer {
        slots: e.cache.as_ref().map_or(0, |c| c.slots as usize),
        gpu: true,
        ..Default::default()
    };
    let mut pass = [Pass::default()];
    assert_eq!(compile(&c, &[l], &mut pass, &mut [0]), 0);
    pass[0]
}

fn compile(c: &Chunk, layers: &[Layer], passes: &mut [Pass], copies: &mut [usize]) -> usize {
    #[cfg(feature = "blood")]
    {
        // SAFETY: matching C-layout records in qwen_graph.blood. Both mutable
        // slices are disjoint and borrowed for this synchronous call only.
        crate::blood::checked(unsafe {
            raptor_qwen_graph(
                c,
                layers.as_ptr(),
                layers.len(),
                passes.as_mut_ptr(),
                passes.len(),
                copies.as_mut_ptr(),
                copies.len(),
            )
        })
    }
    #[cfg(not(feature = "blood"))]
    compile_ref(c, layers, passes, copies)
}

#[cfg(any(not(feature = "blood"), test))]
fn compile_ref(c: &Chunk, layers: &[Layer], passes: &mut [Pass], copies: &mut [usize]) -> usize {
    let mut staged = 0;
    let mut linear = 0;
    let mut full = 0;
    for (i, l) in layers.iter().enumerate() {
        let state = if l.linear { linear } else { full };
        let mixer = if l.linear {
            linear += 1;
            if c.multi {
                LINEAR_ROWS
            } else if c.replay {
                LINEAR_REPLAY
            } else if c.verify {
                LINEAR_SNAPSHOT
            } else {
                LINEAR_SINGLE
            }
        } else {
            full += 1;
            if c.multi {
                FULL_ROWS
            } else {
                FULL_SINGLE
            }
        };
        let split = i > 0 && if c.rows <= 4 { i == c.split } else { i.is_multiple_of(c.every) };
        let ffn = !(i + 1 == layers.len() && !c.logits && !c.collect);
        let gpu = l.gpu && ffn;
        let grouped = gpu && !c.multi && c.rows >= if l.host { 32 } else { 8 } && l.tiled;
        let stage = grouped && l.host && l.stage;
        if stage && c.async_copy {
            copies[staged] = i;
            staged += 1;
        }
        let max = if c.multi || c.verify { c.wide_ids } else { c.ids };
        let cached = gpu && !grouped && l.slots != 0 && c.rows * c.used <= max.min(l.slots);
        let fused = gpu && super::fuse_shared(c.rows as u32, c.used, l.slots as u32, c.overlap);
        passes[i] = Pass {
            state,
            mixer,
            split,
            ffn,
            grouped,
            stage,
            cached,
            fused,
            overlap: cached && fused && c.overlap,
            seed: stage && c.seed && c.logits && l.slots > 0,
        };
    }
    staged
}

// All consecutive rows share the same indexer geometry. Independent slot
// rows retain their per-sequence attention path.
#[repr(C)]
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Attention {
    pub pool_first: usize,
    pub pool_count: usize,
    pub top_pool: usize,
    pub stride: usize,
    pub sparse: bool,
    pub prefill: bool,
}

#[repr(C)]
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Rollback {
    pub slot: usize,
    pub drop: usize,
    pub replay: usize,
    pub old_start: usize,
    pub old_rows: usize,
    pub new_start: usize,
    pub new_rows: usize,
}

#[cfg(feature = "blood")]
unsafe extern "C" {
    fn raptor_qwen_attention(pos: usize, rows: usize, cap: usize, pool: usize, top: usize, dense: bool, out: &mut Attention);
    fn raptor_qwen_rollback(rows: usize, index: usize, history: usize, wide: bool, out: &mut Rollback) -> bool;
}

pub(super) fn attention(pos: usize, rows: usize, cap: usize, pool: usize, top: usize, dense: bool) -> Attention {
    #[cfg(feature = "blood")]
    {
        let mut plan = Attention::default();
        // SAFETY: The matching QwenAttention record is exclusively borrowed.
        unsafe {
            raptor_qwen_attention(pos, rows, cap, pool, top, dense, &mut plan);
        }
        crate::blood::check_trap();
        plan
    }
    #[cfg(not(feature = "blood"))]
    attention_ref(pos, rows, cap, pool, top, dense)
}

#[cfg(any(test, not(feature = "blood")))]
fn attention_ref(pos: usize, rows: usize, cap: usize, pool: usize, top: usize, dense: bool) -> Attention {
    let width = pool.max(1);
    let top_pool = top / width;
    Attention {
        pool_first: pos / width,
        pool_count: (pos + rows) / width - pos / width,
        top_pool,
        stride: cap / width + 8,
        sparse: pool > 0 && pos + rows > top_pool * pool + pool - 1 && !dense,
        prefill: rows >= 16,
    }
}

pub(super) fn rollback(rows: usize, index: usize, history: usize, wide: bool) -> Option<Rollback> {
    #[cfg(feature = "blood")]
    {
        let mut plan = Rollback::default();
        // SAFETY: The matching QwenRollback record is exclusively borrowed.
        crate::blood::checked(unsafe { raptor_qwen_rollback(rows, index, history, wide, &mut plan) }).then_some(plan)
    }
    #[cfg(not(feature = "blood"))]
    rollback_ref(rows, index, history, wide)
}

#[cfg(any(test, not(feature = "blood")))]
fn rollback_ref(rows: usize, index: usize, history: usize, wide: bool) -> Option<Rollback> {
    let kept = index.checked_add(1)?;
    if kept >= rows {
        return None;
    }
    Some(Rollback {
        slot: if wide { 0 } else { index },
        drop: if wide { rows } else { rows - kept },
        replay: if wide { kept } else { 0 },
        old_start: kept,
        old_rows: history.saturating_sub(kept),
        new_start: kept.saturating_sub(history),
        new_rows: kept.min(history),
    })
}

#[cfg(all(test, feature = "blood"))]
mod tests {
    use super::*;

    #[test]
    fn qwen_indexer_matches_original_pool_boundaries() {
        for pool in [0, 1, 2, 3, 4, 8] {
            for pos in [0, 1, 2046, 2047, 2048, 2049, 2051, 2052, 8192] {
                for rows in [1, 2, 4, 15, 16, 17, 512] {
                    for dense in [true, false] {
                        assert_eq!(
                            attention(pos, rows, 16384, pool, 2048, dense),
                            attention_ref(pos, rows, 16384, pool, 2048, dense)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn qwen_rejection_plan_matches_serial_and_wide_snapshots() {
        for rows in [0, 1, 2, 3, 4, 8, 16] {
            for index in (0..=rows).chain([usize::MAX]) {
                for history in [0, 1, 3, 8, 32] {
                    for wide in [false, true] {
                        assert_eq!(rollback(rows, index, history, wide), rollback_ref(rows, index, history, wide));
                    }
                }
            }
        }
    }

    #[test]
    fn verify_size_and_checkpoint_mode_match_reference() {
        for capacity in 0..=4 {
            for rows in 0..=17 {
                for logits in [false, true] {
                    assert_eq!(verify(rows, capacity, 16, logits), verify_ref(rows, capacity, 16, logits));
                }
            }
        }
    }

    #[test]
    fn chunk_schedule_matches_recorder_decisions() {
        let layers: Vec<_> = (0..47)
            .map(|i| Layer {
                slots: [0, 15, 16, 31, 32, 64, 128][i % 7],
                linear: i % 4 != 3,
                gpu: i % 13 != 4,
                host: i % 3 != 0,
                tiled: i % 5 != 1,
                stage: i % 11 != 2,
            })
            .collect();
        for rows in [1, 2, 3, 4, 5, 7, 8, 16, 31, 32, 160, 2048] {
            for flags in 0..128 {
                let c = Chunk {
                    rows,
                    used: 8,
                    ids: crate::expert_cache::MAX_IDS,
                    wide_ids: crate::expert_cache::MAX_IDS_LIMIT,
                    split: 5,
                    every: 8,
                    multi: flags & 3 == 1,
                    verify: flags & 3 >= 2,
                    replay: flags & 3 == 3,
                    logits: flags & 4 != 0,
                    collect: flags & 8 != 0,
                    overlap: flags & 16 != 0,
                    async_copy: flags & 32 != 0,
                    seed: flags & 64 != 0,
                };
                let mut expected = [Pass::default(); 47];
                let mut actual = expected;
                let mut copies = [usize::MAX; 47];
                let mut queue = copies;
                let n = compile_ref(&c, &layers, &mut expected, &mut copies);
                assert_eq!(compile(&c, &layers, &mut actual, &mut queue), n);
                assert_eq!(actual, expected, "rows {rows}, flags {flags}");
                assert_eq!(queue, copies);
            }
        }
    }

    #[test]
    fn invalid_graph_does_not_write_partial_schedule() {
        let c = Chunk {
            rows: 1,
            every: 8,
            ..Default::default()
        };
        let layers = [Layer::default(); 2];
        let mut out = [Pass::default(); 2];
        assert_eq!(compile(&c, &layers, &mut out, &mut [0]), usize::MAX);
        assert_eq!(compile(&Chunk { rows: 0, ..c }, &layers, &mut out, &mut [0; 2]), usize::MAX);
        assert_eq!(out, [Pass::default(); 2]);
    }
}

#[test]
fn snapshot_tail_keeps_experts_until_a_stage_write() {
    let mut graph = Graph::default();
    graph.passes.resize(
        40,
        Pass {
            cached: true,
            ..Pass::default()
        },
    );
    assert!(!graph.overwrites_stages());
    graph.passes[12].stage = true;
    assert!(graph.overwrites_stages());
    graph.passes[12].stage = false;
    graph.copies.push(23);
    assert!(graph.overwrites_stages());
}
