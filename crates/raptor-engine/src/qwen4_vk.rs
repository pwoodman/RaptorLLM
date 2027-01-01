//! Vulkan executor for `qwen4exp`: hyper-connection mixers, gated DeltaNet / gated attention, router, shared
//! expert, routed experts and the output head all run on the GPU in one submit per token (two when the PLE layer
//! is reached). The routed experts live in VRAM for as many layers as fit, the rest in host-visible GTT memory that
//! the GPU reads over PCIe; layers that fit in neither fall back to the CPU (`Qwen4Exec`, which is also the
//! numerical reference and does the PLE n-gram gather).
mod graph;
mod snapshot;

use crate::exec::{EngineError, Executor, Out, SlotStep};
use crate::qwen4_exec::{Hc, Mat, Mixer, Qwen4Exec};
use raptor_gguf::GgufFile;
use raptor_vk::{Buffer, VkContext, WType};
use std::sync::Arc;

/// Records with deferred barriers (RAPTOR_QWEN4_DEFER=0 turns them off): a dispatch is followed by a barrier only where
/// the recording asks for one, so independent work in one phase (the down experts' cache fill next to the gate/up
/// matvecs, the shared expert next to the routed ones, q/k/v and the router) can overlap on the GPU.
fn defer_barriers() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RAPTOR_QWEN4_DEFER").map_or(true, |v| v != "0"))
}

fn fill_overlap_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| defer_barriers() && std::env::var("RAPTOR_QWEN4_FILL_OVERLAP").is_ok_and(|v| v == "1"))
}

fn down_batch_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("RAPTOR_QWEN4_DOWN_BATCH").is_ok_and(|v| v == "1"))
}

/// Return the number of dispatches and slots per dispatch. The down projection
/// has one contiguous activation row per routed ID, unlike gate/up which share
/// an activation across the experts of each token.
fn down_dispatches(enabled: bool, rows: u32, used: u32, strides: (u32, u32), matrix: (u32, u32)) -> (u32, u32) {
    let per_token = (rows, used);
    if !enabled || !(2..=4).contains(&rows) || used == 0 || strides != matrix || matrix.0 == 0 || matrix.1 == 0 {
        return per_token;
    }
    let Some(slots) = rows.checked_mul(used) else {
        return per_token;
    };
    // Keep qmv_id_batch on the same arithmetic path. Its integer-dot variant
    // accepts up to 32 slots and the recorder has 64 MiB of Q8 scratch.
    if slots > 32 || slots.checked_mul(matrix.1).is_none() || u64::from(slots) * u64::from(matrix.0) * 3 > 2 * 64 * 1024 * 1024 {
        return per_token;
    }
    (1, slots)
}

#[test]
fn routed_down_batch_requires_contiguous_short_rows() {
    let shape = (512, 2048);
    for rows in 2..=4 {
        assert_eq!(down_dispatches(false, rows, 8, shape, shape), (rows, 8));
        assert_eq!(down_dispatches(true, rows, 8, shape, shape), (1, rows * 8));
    }
    assert_eq!(down_dispatches(true, 2, 16, shape, shape), (1, 32));
    for (rows, used) in [(0, 8), (1, 8), (5, 4), (3, 11), (4, 0), (4, u32::MAX)] {
        assert_eq!(down_dispatches(true, rows, used, shape, shape), (rows, used));
    }
    for strides in [(511, 2048), (512, 2047)] {
        assert_eq!(down_dispatches(true, 2, 8, strides, shape), (2, 8));
    }
    for invalid in [(0, 2048), (512, 0), (1 << 22, 2048), (512, u32::MAX)] {
        assert_eq!(down_dispatches(true, 2, 8, invalid, invalid), (2, 8));
    }
}

/// Single-row GPU layers already interleave the shared expert and router. Extend this to
/// short batches only when every routed ID fits in one cache lookup. The recorder retains
/// at most four independently quantized input rows across the two cache fills.
#[cfg(any(not(feature = "blood"), test))]
fn fuse_shared(bt: u32, used: usize, slots: u32, overlap: bool) -> bool {
    bt == 1 || (overlap && used > 0 && (2..=4).contains(&bt) && used <= crate::expert_cache::MAX_IDS.min(slots as usize) / bt as usize)
}

fn prequantize_for_fill(ty: WType, overlap: bool) -> bool {
    matches!(ty, WType::Q4K | WType::Q5K | WType::Q6K | WType::IQ4XS | WType::Q8_0)
        || (overlap && matches!(ty, WType::Q3K | WType::IQ3S | WType::IQ3XXS))
}

#[test]
fn shared_overlap_requires_a_complete_short_lookup() {
    assert!(fuse_shared(1, 8, 0, false));
    assert!(!fuse_shared(2, 8, 32, false));
    for rows in 2..=4 {
        assert!(fuse_shared(rows, 8, rows * 8, true));
        assert!(!fuse_shared(rows, 8, rows * 8 - 1, true));
        assert!(!fuse_shared(rows, 8, 0, true));
    }
    assert!(!fuse_shared(4, 16, 128, true));
    assert!(!fuse_shared(5, 4, 128, true));
    assert!(!fuse_shared(32, 1, 128, true));
    for ty in [WType::Q3K, WType::IQ3S, WType::IQ3XXS] {
        assert!(!prequantize_for_fill(ty, false));
        assert!(prequantize_for_fill(ty, true));
    }
    for overlap in [false, true] {
        assert!(prequantize_for_fill(WType::Q4K, overlap));
        assert!(!prequantize_for_fill(WType::F16, overlap));
    }
}

/// Main-queue sync points reserved for one prefill chunk (`run_inputs`): on drop, the ones never submitted (early
/// exit, error) are signaled from the host so no copy waits on them forever.
struct MainPoints<'a>(&'a Arc<VkContext>, u64, bool);

impl Drop for MainPoints<'_> {
    fn drop(&mut self) {
        if self.2 {
            self.0.release_main_points(self.1);
        }
    }
}

fn be(e: raptor_vk::VkError) -> EngineError {
    EngineError::Backend(e.to_string())
}

fn check_request_control(control: Option<&crate::engine::RequestControl>, multi: bool) -> Result<(), EngineError> {
    if !multi {
        if let Some(control) = control {
            control.check()?;
        }
    }
    Ok(())
}

#[test]
fn request_control_does_not_cancel_shared_rows() {
    let control = crate::engine::RequestControl::default();
    assert!(check_request_control(None, false).is_ok());
    assert!(check_request_control(Some(&control), false).is_ok());
    control.cancel();
    assert!(matches!(check_request_control(Some(&control), false), Err(EngineError::Cancelled)));
    assert!(check_request_control(Some(&control), true).is_ok());
    let expired = crate::engine::RequestControl::new(Some(std::time::Instant::now()));
    assert!(matches!(check_request_control(Some(&expired), false), Err(EngineError::Timeout)));
    assert!(check_request_control(Some(&expired), true).is_ok());
    expired.cancel();
    assert!(matches!(check_request_control(Some(&expired), false), Err(EngineError::Cancelled)));
}

struct GMat {
    buf: Buffer,
    ty: WType,
    k: u32,
    m: u32,
    row_bytes: u64,
}

impl GMat {
    fn rows_off(&self, rows: u32) -> u64 {
        rows as u64 * self.row_bytes
    }
}

struct GHc {
    norm: Buffer,
    down: GMat,
    up: GMat,
    /// Whether `down` also produces the `hc` inject values (4 extra rows).
    inject: bool,
}

/// Sparse-attention indexer of a full layer on the device, with its caches of raw and pooled keys.
struct GIdx {
    q_proj: GMat,
    k_proj: GMat,
    q_norm: Buffer,
    k_norm: Buffer,
    raw: Buffer,
    pooled: Buffer,
}

// One per layer, built once and borrowed in the hot path. Keep the GPU buffer handles inline.
#[allow(clippy::large_enum_variant)]
enum GMixer {
    Linear {
        qkvz: GMat,
        ba: GMat,
        out: GMat,
        conv_w: Buffer,
        dt_bias: Buffer,
        a: Buffer,
        norm: Buffer,
        conv_state: Buffer,
        ssm_state: Buffer,
    },
    Full {
        q: GMat,
        k: GMat,
        v: GMat,
        o: GMat,
        q_norm: Buffer,
        k_norm: Buffer,
        /// This layer's own KV buffer (one per attention layer: no shared 4 GiB-limited buffer, and a layer can be
        /// replaced by a bigger one without touching the others).
        kv: Buffer,
        idx: Option<GIdx>,
    },
}

/// Routed experts of one layer on the device: stacked `[n_expert]` tensors in VRAM or host-visible GTT.
struct GExp {
    gate: GMat,
    up: GMat,
    down: GMat,
    g_slice: u64,
    u_slice: u64,
    d_slice: u64,
    in_gtt: bool,
    /// VRAM LRU cache of this host-resident layer's experts (decode and short batches).
    cache: Option<crate::expert_cache::ExpertCache>,
}

/// Per-token embedding (PLE) layer on the device: low-rank key/value projections of the n-gram embedding gate the
/// residual streams, plus a dilated depthwise conv over the history of earlier normalized vectors.
struct GPle {
    key: GMat,
    value: GMat,
    norm_key: Buffer,
    norm_query: Buffer,
    norm_conv: Buffer,
    conv: Buffer,
}

/// Rows of the prompt tail the MTP head can warm its KV with in one submit.
const MTP_WARM_ROWS: usize = 256;

/// The MTP head on the device: one full-attention block with its own KV / indexer caches, the `eh_proj` fusing the
/// token embedding with the main model's 4-stream residual, and its head mixer. Its routed experts live in host memory.
struct GMtp {
    device_bytes_at_load: u64,
    layer: GLayer,
    /// Independent token capacity for the MTP drafter's own KV/indexer buffers (starts at `MTP_CAP0`,
    /// grows only if a single response generates past it, instead of scaling with prompt context).
    cap: usize,
    eh: GMat,
    enorm: Buffer,
    hnorm: Buffer,
    head: GHc,
    /// `[stream][enorm(e); hnorm(h_s)]` input rows of `eh_proj`.
    in4: Buffer,
    emb: Buffer,
    /// Warm-up inputs: residual rows and embeddings of up to `MTP_WARM_ROWS` pairs.
    hrows: Buffer,
    erows: Buffer,
    amax: Buffer,
}

/// Speculative-verify state: DeltaNet rollback snapshots (one slot per verified token but the last), the PLE history
/// before the chunk, and per-row logits / argmax outputs.
struct Ver {
    /// Per linear layer: (conv snapshots, ssm snapshots), `cap` slots each.
    snaps: Vec<(Buffer, Buffer)>,
    ple_snap: Buffer,
    vlogits: Buffer,
    vargmax: Buffer,
    cap: usize,
}

struct GLayer {
    ple: Option<GPle>,
    exp: Option<GExp>,
    hc_attn: GHc,
    hc_ffn: GHc,
    mixer: GMixer,
    router: GMat,
    gate_sh: GMat,
    up_sh: GMat,
    down_sh: GMat,
    sg: GMat,
}

struct Bufs {
    ple_e: Buffer,
    ple_key: Arc<Buffer>,
    ple_keyn: Arc<Buffer>,
    ple_qn: Arc<Buffer>,
    ple_val: Arc<Buffer>,
    ple_g: Arc<Buffer>,
    ple_nrm: Buffer,
    /// The last `(kern - 1) * dil` normalized PLE vectors before the current chunk, oldest first (zero when missing).
    ple_hist: Buffer,
    ple_tmp: Buffer,
    res: Buffer,
    xn: Buffer,
    li: Buffer,
    lo: Buffer,
    inj_a: Buffer,
    inj_f: Buffer,
    gate: Buffer,
    mixed: Buffer,
    block: Buffer,
    moe_up: Buffer,
    qkv_raw: Arc<Buffer>,
    z: Arc<Buffer>,
    alpha: Buffer,
    beta: Buffer,
    qkv_conv: Arc<Buffer>,
    dn_out: Arc<Buffer>,
    dn_norm: Arc<Buffer>,
    q_full: Arc<Buffer>,
    q: Buffer,
    g: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    router: Buffer,
    sh_g: Buffer,
    sh_u: Buffer,
    sh_mid: Buffer,
    sh_out: Buffer,
    sg: Buffer,
    moe_list: Buffer,
    factors: Buffer,
    /// (t, h, w) RoPE triple of each token of the chunk, and of every cache position (for the indexer's block keys).
    rope_pos: Buffer,
    pos3_all: Buffer,
    cache_ids: Buffer,
    cache_misses: Buffer,
    idx_k: Buffer,
    idx_q: Buffer,
    idx_score: Buffer,
    idx_ids: Buffer,
    idx_cnt: Buffer,
    top_ids: Buffer,
    top_w: Buffer,
    e_gate: Arc<Buffer>,
    e_up: Arc<Buffer>,
    e_act: Arc<Buffer>,
    e_tmp: Buffer,
    logits: Buffer,
    pt: Buffer,
}

/// Model widths the chunk-sized scratch (`Bufs`) is built from (`make_bufs`).
#[derive(Clone)]
struct BufDims {
    n: usize,
    hc: usize,
    q_dim: usize,
    conv_ch: usize,
    vh_sd: usize,
    vh: usize,
    kv_dim: usize,
    n_exp: usize,
    n_used: usize,
    ple_dim: usize,
    ple_hist_rows: usize,
    hc_out: usize,
    n_ff_sh: usize,
    n_ff_exp: usize,
    idx_dim: usize,
    idx_heads: usize,
    idx_top_k: usize,
    idx_kpool: usize,
    n_vocab: usize,
}

/// The scratch for prefill chunks of `p` tokens (and the sequence buffers sized with it: PLE history, the RoPE triples
/// for `cap` positions plus `pad`, the page table `pt`).
fn make_bufs(ctx: &Arc<VkContext>, d: &BufDims, p: usize, cap: usize, pad: usize, pt: Buffer) -> Result<Bufs, EngineError> {
    let z = |n: usize| zeros(ctx, n);
    // Scratch with disjoint lifetimes shares memory. The PLE temporaries are live only inside `rec_ple`, between
    // two layers, when the mixer scratch of the previous layer is dead; the routed-expert intermediates are live
    // only in the FFN half of a layer, when the DeltaNet scratch is dead. A global barrier separates the halves.
    let own = |len: usize| zeros(ctx, len).map(Arc::new);
    let share = |donor: &Arc<Buffer>, len: usize| -> Result<Arc<Buffer>, EngineError> {
        if donor.size() >= (len * 4) as u64 {
            Ok(donor.clone())
        } else {
            own(len)
        }
    };
    let (qkv_raw, qkv_conv, q_full) = (own(p * d.conv_ch)?, own(p * d.conv_ch)?, own(p * 2 * d.q_dim)?);
    let (dn_z, dn_out, dn_norm) = (own(p * d.vh_sd)?, own(p * d.vh_sd)?, own(p * d.vh_sd)?);
    let ple_key = share(&qkv_raw, p * d.hc * d.n)?;
    let ple_keyn = share(&qkv_conv, p * d.hc * d.n)?;
    let ple_qn = share(&q_full, p * d.hc * d.n)?;
    // `ple_key` is dead once its norm is written, before `ple_gate` writes `ple_g` (a barrier sits between).
    let ple_g = ple_key.clone();
    let ple_val = share(&dn_norm, p * d.n)?;
    let e_gate = share(&dn_z, p * d.n_used * d.n_ff_exp.max(512))?;
    let e_up = share(&dn_out, p * d.n_used * d.n_ff_exp.max(512))?;
    let e_act = share(&dn_norm, p * d.n_used * d.n_ff_exp.max(512))?;
    Ok(Bufs {
        res: z(p * d.hc * d.n)?,
        xn: z(p * d.hc * d.n)?,
        li: z(p * (d.hc * d.n).min(512).max(d.hc_out))?,
        ple_e: z(p * d.ple_dim)?,
        ple_key,
        ple_keyn,
        ple_qn,
        ple_val,
        ple_g,
        ple_nrm: z(p * d.hc * d.n)?,
        ple_hist: z(d.ple_hist_rows * d.hc * d.n)?,
        ple_tmp: z(d.ple_hist_rows * d.hc * d.n)?,
        lo: z(p * d.hc_out.max(256))?,
        inj_a: z(p * d.hc.max(4))?,
        inj_f: z(p * d.hc.max(4))?,
        gate: z(p * d.hc * d.n)?,
        mixed: z(p * d.n)?,
        block: z(p * d.n)?,
        moe_up: z(p * d.n)?,
        qkv_raw,
        z: dn_z,
        alpha: z(p * d.vh)?,
        beta: z(p * d.vh)?,
        qkv_conv,
        dn_out,
        dn_norm,
        q_full,
        q: z(p * d.q_dim)?,
        g: z(p * d.q_dim)?,
        k: z(p * d.kv_dim)?,
        v: z(p * d.kv_dim)?,
        attn: z(p * d.q_dim)?,
        router: z(p * d.n_exp)?,
        sh_g: z(p * d.n_ff_sh.max(512))?,
        sh_u: z(p * d.n_ff_sh.max(512))?,
        sh_mid: z(p * d.n_ff_sh.max(512))?,
        sh_out: z(p * d.n)?,
        sg: z(p * 4)?,
        moe_list: z(d.n_exp * (p + 1))?,
        factors: z(16)?,
        rope_pos: z(p * 3)?,
        pos3_all: z((cap + pad) * 3)?,
        cache_ids: z(crate::expert_cache::MAX_IDS_LIMIT)?,
        cache_misses: z(1 + 2 * crate::expert_cache::MAX_IDS_LIMIT)?,
        idx_k: z(p * d.idx_dim.max(1))?,
        idx_q: z(p * d.idx_heads.max(1) * d.idx_dim.max(1))?,
        idx_score: z((raptor_vk::idx_score_slice() as usize) * (cap / d.idx_kpool.max(1) + 8))?,
        idx_ids: z(p * (d.idx_top_k / d.idx_kpool.max(1)).max(1))?,
        idx_cnt: z(p)?,
        top_ids: z(p * d.n_used)?,
        top_w: z(p * d.n_used)?,
        e_gate,
        e_up,
        e_act,
        e_tmp: z(p * d.n_used.max(d.hc) * d.n)?,
        logits: z(d.n_vocab)?,
        pt,
    })
}

/// Everything one sequence leaves behind on the device and the CPU: full-attention KV and indexer key caches, DeltaNet
/// conv/SSM states, the RoPE triples of its positions, the PLE conv history and the token history. The working
/// sequence's set lives in the layers and `Bufs`; each multi-slot sequence owns one, exchanged with the working one by
/// handle (`swap_seq`), so loading or saving a slot copies nothing.
struct SeqSet {
    cap: usize,
    /// Whether this set's buffers are in host-visible GTT memory (VRAM was full when it was made).
    gtt: bool,
    /// Per full-attention layer: KV, and the indexer's (raw, pooled) key caches.
    full: Vec<(Buffer, Option<(Buffer, Buffer)>)>,
    /// Per linear layer: (conv state, SSM state).
    lin: Vec<(Buffer, Buffer)>,
    pos3_all: Buffer,
    ple_hist: Buffer,
    cpu: crate::qwen4_exec::State,
    /// Per-slot MTP drafter state (own KV / indexer caches and capacity), swapped with `GMtp` around a step.
    mtp: Option<MtpSlot>,
    /// Deferred single-row drafter KV gap-fills belonging to this slot (see `pending_mtp_warm`).
    pending_warm: Vec<(Vec<f32>, u32, usize)>,
}

/// One allocation plan is used both for placement and for creating the buffers.
#[derive(Clone, Copy)]
struct DraftLayout {
    cap: usize,
    kv: u64,
    index: Option<(u64, u64)>,
    raw_gtt: bool,
}

impl DraftLayout {
    fn vram(self) -> u64 {
        self.kv + self.index.map_or(0, |(raw, pooled)| pooled + if self.raw_gtt { 0 } else { raw })
    }
}

#[test]
fn slot_mtp_budget_counts_only_device_buffers() {
    let mut plan = DraftLayout {
        cap: 256,
        kv: 4096,
        index: Some((1024, 512)),
        raw_gtt: false,
    };
    assert_eq!(plan.vram(), 5632);
    plan.raw_gtt = true;
    assert_eq!(plan.vram(), 4608);
    plan.index = None;
    assert_eq!(plan.vram(), 4096);
}

/// Per-slot buffers of the native MTP drafter block (Qwen4 multi-slot MTP).
struct MtpSlot {
    kv: Buffer,
    raw: Option<Buffer>,
    pooled: Option<Buffer>,
    cap: usize,
}

/// One row of a multi-slot decode step: the sequence's slot, its cache position and its RoPE position.
#[derive(Clone, Copy)]
struct RowSeq {
    slot: usize,
    pos: usize,
    rope: i32,
}

/// Most sequences one multi-slot submit carries (more are run in groups).
const MAX_ROWS: usize = 8;

/// Per-row scratch of a multi-slot step: the sequence-state kernels read and write rows at offset 0, so each row's
/// slice is copied here, stepped against its own sequence's state, and copied back.
struct RowScratch {
    qkv_raw: Buffer,
    alpha: Buffer,
    beta: Buffer,
    qkv_conv: Buffer,
    dn_out: Buffer,
    q: Buffer,
    attn: Buffer,
    idx_q: Buffer,
    idx_ids: Buffer,
    idx_cnt: Buffer,
    ple_nrm: Buffer,
    ple_g: Buffer,
    ple_res: Buffer,
    ple_tmp: Buffer,
}

pub struct Qwen4VkExec {
    graph: graph::Graph,
    layer_loads: Vec<crate::engine::profile::LayerLoad>,
    request_control: Option<crate::engine::RequestControl>,
    fixed_weights: u64,
    cpu: Qwen4Exec,
    ctx: Arc<VkContext>,
    layers: Vec<GLayer>,
    head: GHc,
    output: GMat,
    b: Bufs,
    /// VRAM copies of one layer's experts (gate, up, down) for the grouped matmuls over host-resident layers.
    stage: Option<[Buffer; 3]>,
    /// Second staging set (`stage_overlap`): prefill copies the next host layer's experts into one set while the
    /// current layer's matmuls read the other.
    stage2: Option<[Buffer; 3]>,
    /// Only completed asynchronous copies can supply subsequent short steps.
    keep_staged: bool,
    staged_layers: [Option<usize>; 2],
    /// Host-resident experts are read in place by the prefill matmuls, with no staging copy (`direct_host_experts`).
    direct_host: bool,
    /// Plain single-token decode on discrete RDNA 4 with automatic placement.
    plain_rdna4: bool,
    /// Context limit, and the token capacity the KV, indexer and MTP caches are allocated for now (`grow`).
    max_ctx: usize,
    cap: usize,
    /// Prefill chunk (tokens): 2048 on 14+ GiB GPUs, 1024 on <=12 GiB GPUs (`RAPTOR_QWEN4_PB` overrides). Raised to
    /// `pb_lend` while a long prompt borrows expert-cache VRAM (`lend_for`).
    pb: usize,
    pb_base: usize,
    /// Bigger chunk a long prompt may borrow expert-cache VRAM for (0: never).
    pb_lend: usize,
    /// Chunk padding of the sequence buffers: `max(pb_base, pb_lend)`.
    pb_pad: usize,
    /// VRAM the expert caches have lent to the bigger chunk's scratch right now (0 when not lending).
    lent: u64,
    bd: BufDims,
    /// First capacity: the tiers are this doubled.
    cap_base: usize,
    shrink_on: bool,
    gguf: Arc<GgufFile>,
    gs: GrowState,
    /// Text RoPE offset (positions after images) and, for the chunk being recorded, whether it needs the multimodal
    /// rotary kernel (and otherwise at which position its rotation starts).
    delta: i64,
    /// RAPTOR_QWEN4_PROF: wall-clock seconds per phase of single-token steps, summed (see `run_inputs`).
    prof: Option<([f64; 8], usize)>,
    /// RAPTOR_QWEN4_TRACE=file: the routed expert ids of every layer for every decoded token (cache studies).
    trace: Option<(Buffer, std::io::BufWriter<std::fs::File>)>,
    chunk_mrope: bool,
    chunk_rope0: i64,
    logits: Vec<f32>,
    hidden: Vec<f32>,
    ple_layer: Option<usize>,
    mtp: Option<GMtp>,
    ver: Option<Ver>,
    /// Drafted tokens per verify the snapshots are sized for (set by `reserve_verify_state`).
    ver_cap: usize,
    block_rows: usize,
    /// Wide verifies checkpoint once before the block and replay only on rejection.
    replay_block: Option<(usize, Vec<u32>)>,
    /// Tokens of the verify chunk being run (0 outside verify).
    vbt: usize,
    /// Whether the running verify chunk reads its per-row logits back (sampled verify); greedy verify needs only the
    /// device argmax of each row (~1 MB of logits per row saved).
    vlogits_out: bool,
    /// Verify outputs of the last verify: logits rows, argmax per row, and the 4-stream residual rows.
    vout: (Vec<f32>, Vec<u32>, Vec<f32>),
    /// Also read back the last token's 4-stream residual (the MTP head's `h`) after a plain forward.
    want_h: bool,
    h_last: Vec<f32>,
    /// Prefill tail collection: first chunk-local row whose residual is wanted, and the rows read back.
    collect_from: Option<usize>,
    collected: Vec<f32>,
    /// Single-row MTP KV gap-fills deferred from `mtp_warm` and folded into the next `mtp_draft_step` submit.
    pending_mtp_warm: Vec<(Vec<f32>, u32, usize)>,
    /// PLE conv kernel and dilation (1, 1 without PLE).
    ple_conv: (u32, u32),
    n_vocab: usize,
    /// Multi-slot sequence states by slot id (`slot_state_alloc`).
    slots: Vec<Option<SeqSet>>,
    /// Finished sequences parked in host memory by the engine (`park_sequence`): the valid length and a copy of the set.
    parked: Vec<Option<(usize, SeqSet)>>,
    /// Whether the working sequence's buffers are in GTT (a slot's set swapped in).
    seq_gtt: bool,
    /// Rows of the multi-slot step being recorded (empty: the chunk is consecutive tokens of the working sequence).
    rows: Vec<RowSeq>,
    row_scratch: Vec<RowScratch>,
    /// Logits of every row of a multi-slot step (`MAX_ROWS` x vocabulary), and the last step's rows read back.
    row_logits_buf: Option<Buffer>,
    row_logits: Vec<f32>,
    /// Token capacity the capacity-sized scratch (`idx_score`, the identity page table) is allocated for: the largest
    /// capacity of the working set and every slot set.
    scratch_cap: usize,
}

/// One input position: its embedding (token or image), the token the PLE hash sees, and its RoPE triple.
struct Inp {
    emb: Vec<f32>,
    hist_tok: u32,
    rope: [i32; 3],
}

fn upload_mat(ctx: &Arc<VkContext>, g: &GgufFile, m: &Mat) -> Result<GMat, EngineError> {
    let ty = WType::from_ggml(m.info.ty).map_err(be)?;
    let raw = g.tensor_data(&m.info);
    let buf = ctx.create_device_buffer(raw.len() as u64).map_err(be)?;
    ctx.upload(&buf, 0, raw).map_err(be)?;
    let k = m.info.ne[0] as u32;
    Ok(GMat {
        buf,
        ty,
        k,
        m: m.info.ne[1] as u32,
        row_bytes: ty.row_bytes(k) as u64,
    })
}

/// Uploads a stacked expert tensor to VRAM (`gtt == false`) or into host-visible GTT memory.
fn upload_experts(ctx: &Arc<VkContext>, g: &GgufFile, m: &Mat, gtt: bool) -> Result<GMat, EngineError> {
    let ty = WType::from_ggml(m.info.ty).map_err(be)?;
    let raw = g.tensor_data(&m.info);
    let buf = if gtt {
        ctx.create_gtt_buffer_from_slice(raw).map_err(be)?
    } else {
        let b = ctx.create_device_buffer(raw.len() as u64).map_err(be)?;
        ctx.upload(&b, 0, raw).map_err(be)?;
        b
    };
    let k = m.info.ne[0] as u32;
    Ok(GMat {
        buf,
        ty,
        k,
        m: m.info.ne[1] as u32,
        row_bytes: ty.row_bytes(k) as u64,
    })
}

fn upload_f32(ctx: &Arc<VkContext>, data: &[f32]) -> Result<Buffer, EngineError> {
    let buf = ctx.create_device_buffer((data.len() * 4).max(16) as u64).map_err(be)?;
    ctx.upload(&buf, 0, bytemuck::cast_slice(data)).map_err(be)?;
    Ok(buf)
}

fn zeros(ctx: &Arc<VkContext>, n: usize) -> Result<Buffer, EngineError> {
    upload_f32(ctx, &vec![0f32; n.max(4)])
}

fn zeros_gtt(ctx: &Arc<VkContext>, n: usize) -> Result<Buffer, EngineError> {
    let data = vec![0f32; n.max(4)];
    ctx.create_gtt_buffer_from_slice(bytemuck::cast_slice(&data)).map_err(be)
}

fn zeros_idx_raw(ctx: &Arc<VkContext>, n: usize) -> Result<Buffer, EngineError> {
    if crate::qwen4_exec::qwen4_raw_in_gtt() {
        zeros_gtt(ctx, n)
    } else {
        zeros(ctx, n)
    }
}

/// Replaces `buf` with a `new_bytes` one (zeroed when `zero`); growing copies the old contents over.
fn regrow_in(ctx: &Arc<VkContext>, buf: &mut Buffer, new_bytes: u64, zero: bool, in_gtt: bool) -> Result<(), EngineError> {
    if new_bytes == buf.size() {
        return Ok(());
    }
    let nb = if in_gtt {
        if zero {
            zeros_gtt(ctx, (new_bytes / 4) as usize)?
        } else {
            ctx.create_gtt_buffer(new_bytes).map_err(be)?
        }
    } else if zero {
        zeros(ctx, (new_bytes / 4) as usize)?
    } else {
        ctx.create_device_buffer(new_bytes).map_err(be)?
    };
    // Growing keeps the contents; shrinking is only done when they are dead (a request with no reusable prefix).
    if new_bytes > buf.size() {
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.copy_buf_region(buf, 0, &nb, 0, buf.size());
        rec.finish_and_wait().map_err(be)?;
    }
    *buf = nb;
    Ok(())
}

/// Whether prefill reads host-resident experts in place instead of copying each layer into VRAM staging buffers first.
/// On an APU / integrated GPU "VRAM" is the same system RAM, so the copy only moves bytes from RAM to RAM; there it is
/// on by default. `RAPTOR_QWEN4_NO_STAGE=1` forces it (a discrete card then reads them over PCIe, slower), `0` keeps the
/// copies. Output is bit-identical either way.
fn direct_host_experts(ctx: &VkContext, tel: Option<&raptor_sysfs::amdgpu::GpuTelemetry>) -> bool {
    match std::env::var("RAPTOR_QWEN4_NO_STAGE").ok().as_deref() {
        Some("0") => false,
        Some(_) => true,
        None => ctx.is_integrated() || tel.is_some_and(|t| t.is_apu()),
    }
}

/// The bigger prefill chunk a long prompt may borrow expert-cache VRAM for: `RAPTOR_QWEN4_PB_LEND` (256-3072, `0` off),
/// default 3072; 0 (never) when it is not bigger than the normal chunk `pb`.
fn qwen4_pb_lend(pb: usize) -> usize {
    let n = match std::env::var("RAPTOR_QWEN4_PB_LEND").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(0) => return 0,
        Some(n) => n.clamp(256, 3072),
        None => 3072,
    };
    if n > pb {
        n
    } else {
        0
    }
}

/// Free dedicated VRAM now: amdgpu's figure on an AMD card, the driver's memory budget on other discrete GPUs; `None`
/// on an APU / integrated GPU (no separate VRAM) or when neither is known.
fn dgpu_free(ctx: &VkContext) -> Option<u64> {
    match crate::gpu_mem::amd_telemetry(ctx) {
        Some(t) if t.is_apu() => None,
        Some(t) => Some(t.vram_total_bytes.saturating_sub(t.vram_used_bytes)),
        None if ctx.is_integrated() => None,
        None => ctx.vram_free(),
    }
}

/// Whether `bytes` more fit in VRAM with 256 MiB left free (true without a figure: there only a failed allocation
/// tells).
pub(crate) fn vram_fits(ctx: &VkContext, bytes: u64) -> bool {
    dgpu_free(ctx).is_none_or(|free| free >= bytes + (256 << 20))
}

/// Missing or malformed values use the default grace. Zero explicitly disables idle shrink.
fn idle_grace_ms(value: Option<&str>) -> u64 {
    value.and_then(|s| s.trim().parse().ok()).unwrap_or(30_000)
}

/// First capacity of a multi-slot sequence's caches (`RAPTOR_QWEN4_SLOT_CAP0`, default 2048 tokens).
fn slot_cap0() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("RAPTOR_QWEN4_SLOT_CAP0")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2048)
            .max(256)
    })
}

fn regrow(ctx: &Arc<VkContext>, buf: &mut Buffer, new_bytes: u64, zero: bool) -> Result<(), EngineError> {
    regrow_in(ctx, buf, new_bytes, zero, false)
}

fn upload_hc(ctx: &Arc<VkContext>, g: &GgufFile, hc: &Hc) -> Result<GHc, EngineError> {
    let (down, inject) = match (&hc.down_inject, &hc.down) {
        (Some(d), _) => (upload_mat(ctx, g, d)?, true),
        (None, Some(d)) => (upload_mat(ctx, g, d)?, false),
        _ => unreachable!(),
    };
    Ok(GHc {
        norm: upload_f32(ctx, &hc.norm)?,
        down,
        up: upload_mat(ctx, g, &hc.up)?,
        inject,
    })
}

/// The MTP GGUF that belongs to `g`: `RAPTOR_MTP_FROM`, or `mtp-<file name>` next to it.
fn find_mtp_file(g: &GgufFile) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("RAPTOR_MTP_FROM") {
        return Some(p.into());
    }
    // A combined file carries its own MTP block.
    if crate::qwen4_exec::has_embedded_mtp(g) {
        return Some(g.path.clone());
    }
    // Next to the path as given, then next to the file a symlink points at.
    [Some(g.path.clone()), std::fs::canonicalize(&g.path).ok()]
        .into_iter()
        .flatten()
        .find_map(|path| {
            let name = path.file_name()?.to_str()?;
            let p = path.with_file_name(format!("mtp-{name}"));
            p.is_file().then_some(p)
        })
}

/// VRAM per cached token of the MTP head: its KV (2 KB) and indexer keys (128 floats).
/// MTP head KV + indexer bytes per token (~2.5 KB).
const MTP_KV_PER_TOK: u64 = 2048 + 128 * 4;
/// Initial MTP drafter KV/indexer token capacity (4k tokens = ~10 MiB; `mtp_pos` resets to 0 on every
/// request and only tracks <= 255 warmup rows + generated tokens, never the full prompt context).
const MTP_CAP0: usize = 4096;

/// Where a layer's routed experts live.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Place {
    /// All experts in VRAM.
    Resident,
    /// In host-visible memory, with a VRAM LRU cache of this many experts (0: none).
    Host(usize),
    /// Computed on the CPU from the mmap'd weights.
    Cpu,
}

/// Uploads one layer's routed experts for `pl` (`None` for the CPU): VRAM when resident, host-visible memory with an
/// optional VRAM cache otherwise.
fn build_exp(ctx: &Arc<VkContext>, g: &GgufFile, w: [&Mat; 3], pl: Place, n_exp_total: usize) -> Result<Option<GExp>, EngineError> {
    if pl == Place::Cpu {
        return Ok(None);
    }
    let gtt = pl != Place::Resident;
    let gate = upload_experts(ctx, g, w[0], gtt)?;
    let up = upload_experts(ctx, g, w[1], gtt)?;
    let down = upload_experts(ctx, g, w[2], gtt)?;
    let (g_slice, u_slice, d_slice) = (
        gate.m as u64 * gate.row_bytes,
        up.m as u64 * up.row_bytes,
        down.m as u64 * down.row_bytes,
    );
    let cache = match pl {
        Place::Host(slots) if slots > 0 => crate::expert_cache::ExpertCache::new(ctx, &[g_slice, u_slice, d_slice], n_exp_total, slots),
        _ => None,
    };
    Ok(Some(GExp {
        g_slice,
        u_slice,
        d_slice,
        gate,
        up,
        down,
        in_gtt: gtt,
        cache,
    }))
}

/// State `grow` needs: the VRAM expert budget for a capacity, what the placement depends on, and the placement now.
struct GrowState {
    budget: Box<dyn Fn(usize) -> u64 + Send + Sync>,
    /// Whether the budget for a capacity leaves room for the second staging set (prefill copy overlap).
    stage2_room: Box<dyn Fn(usize) -> bool + Send + Sync>,
    /// `stage2_room` for the capacity planned last.
    room2: bool,
    pi: PlanInputs,
    place: Vec<Place>,
}

/// What the expert placement depends on besides the VRAM budget.
struct PlanInputs {
    lbytes: Vec<u64>,
    /// Layers that live in host memory (the largest ones that fit the host-visible budget).
    host_set: Vec<bool>,
    /// Promotion order and desired cache floor for the remaining host layers.
    /// Empty on unified memory, explicit budgets and the legacy policy.
    promote: Vec<usize>,
    cache_floor: usize,
    // Optional priorities from an independent calibration, one per layer.
    priorities: Vec<usize>,
    max_expert_bytes: u64,
    gtt_budget: u64,
    cache_off: bool,
    min_slots: usize,
    // May be reduced after the verifier, scratch and staging buffers are live.
    max_slots: usize,
}

// Size the one-row head cache in routing groups. A requested zero disables it.
fn head_cache_slots(total: usize, used: usize, requested: Option<usize>) -> usize {
    #[cfg(feature = "blood")]
    {
        crate::blood::checked(unsafe { raptor_head_slots(total, used, requested.unwrap_or(0), requested.is_some()) })
    }
    #[cfg(not(feature = "blood"))]
    {
        let slots = requested.unwrap_or_else(|| used.saturating_mul(6).min(128)).min(total);
        if slots < used {
            0
        } else {
            slots
        }
    }
}

#[test]
fn head_cache_respects_routing_and_overrides() {
    assert_eq!(head_cache_slots(256, 8, None), 48);
    assert_eq!(head_cache_slots(16, 4, None), 16);
    assert_eq!(head_cache_slots(256, 8, Some(0)), 0);
    assert_eq!(head_cache_slots(256, 8, Some(7)), 0);
    assert_eq!(head_cache_slots(256, 8, Some(24)), 24);
}

fn cache_priorities(raw: &str, layers: usize) -> Option<Vec<usize>> {
    let scores = raw.split(',').map(|s| s.trim().parse::<usize>().ok()).collect::<Option<Vec<_>>>()?;
    (scores.len() == layers && scores.iter().all(|s| (50..=150).contains(s))).then_some(scores)
}

#[test]
fn balanced_placement_reserves_one_more_layer_only_for_a_useful_gain() {
    let mut pi = PlanInputs::new(vec![256; 5], 256, 1024);
    pi.cache_off = false;
    pi.min_slots = 12;
    pi.prefer_resident(8, false);
    assert_eq!(pi.plan(656).1, Some(48));
    pi.reserve_more_cache(656, 8);
    assert_eq!(pi.plan(656).1, Some(100));
    assert_eq!(pi.plan(656).0.iter().filter(|&&p| p == Place::Host(100)).count(), 4);
    assert_eq!(pi.plan(1280).0, vec![Place::Resident; 5]);
    pi.prefer_resident(8, false);
    pi.max_slots = 54;
    pi.reserve_more_cache(656, 8);
    assert_eq!(pi.plan(656).1, Some(48));
    pi.promote.clear();
    pi.reserve_more_cache(656, 8);
    assert!(pi.promote.is_empty());
}

#[test]
fn weighted_cache_respects_group_bytes_ceiling_and_verify_rows() {
    let mut pi = PlanInputs::new(vec![256, 256, 512, 512], 256, 1536);
    pi.min_slots = 12;
    pi.cache_off = false;
    pi.priorities = cache_priorities("50, 150, 100,100", 4).unwrap();
    assert_eq!(cache_priorities("50,0", 2), None);
    assert_eq!(cache_priorities("100", 2), None);
    assert_eq!(cache_priorities("100,151", 2), None);
    assert_eq!(pi.plan(384).0, [Place::Host(40), Place::Host(56), Place::Host(48), Place::Host(48)]);
    pi.max_slots = 50;
    for slots in 12..=50 {
        let (plan, _) = pi.plan(slots * 8);
        let sizes = plan
            .iter()
            .map(|p| match p {
                Place::Host(n) => *n,
                _ => panic!(),
            })
            .collect::<Vec<_>>();
        assert!(sizes.iter().all(|&n| n >= 32.min(slots as usize) && n <= 50));
        assert_eq!(sizes[0] + sizes[1], 2 * slots as usize);
        assert_eq!(sizes[2] + sizes[3], 2 * slots as usize);
    }
}

fn affordable_slots(planned: usize, free: u64, per_slot: u64) -> usize {
    #[cfg(feature = "blood")]
    {
        crate::blood::checked(unsafe { raptor_affordable(planned, free, per_slot) })
    }
    #[cfg(not(feature = "blood"))]
    {
        let usable = free.saturating_sub(256 << 20);
        (planned as u64).min(usable / per_slot.max(1)) as usize
    }
}

#[test]
fn expert_slots_respect_live_budget_after_verification() {
    assert_eq!(affordable_slots(128, 200 << 20, 32 << 20), 0);
    assert_eq!(affordable_slots(128, 575 << 20, 32 << 20), 9);
    assert_eq!(affordable_slots(48, 4096 << 20, 32 << 20), 48);
}

#[test]
fn rdna4_placement_reserves_cache_only_for_spilled_layers() {
    let mut pi = PlanInputs::new(vec![256, 256, 512, 512], 128, 1536);
    pi.min_slots = 12;
    pi.cache_off = false;
    pi.prefer_resident(8, false);
    assert_eq!(pi.plan(1536), (vec![Place::Resident; 4], None));
    // Promote the two smaller layers. Each remaining layer gets 48 slots.
    assert_eq!(
        pi.plan(896),
        (vec![Place::Resident, Place::Resident, Place::Host(48), Place::Host(48)], Some(48))
    );
    assert_eq!(pi.plan(895).0.iter().filter(|&&p| p == Place::Resident).count(), 1);
    assert_eq!(pi.plan(256).0, vec![Place::Host(16); 4]);
    pi.cache_off = true;
    assert_eq!(
        pi.plan(896).0,
        vec![Place::Resident, Place::Resident, Place::Host(0), Place::Host(0)]
    );
}

#[test]
fn rdna4_equal_cost_prefers_late_experts_without_changing_capacity() {
    let mut pi = PlanInputs::new(vec![256, 512, 512, 512], 256, 1792);
    pi.cache_off = false;
    pi.min_slots = 12;
    pi.prefer_resident(8, false);
    let (late, slots) = pi.plan(960);
    assert_eq!(late, [Place::Resident, Place::Host(48), Place::Host(48), Place::Resident]);
    pi.promote.sort_by_key(|&i| (pi.lbytes[i], i));
    let (early, original) = pi.plan(960);
    assert_eq!(slots, original);
    assert_eq!(early, [Place::Resident, Place::Resident, Place::Host(48), Place::Host(48)]);
}

#[test]
fn plain_placement_accepts_a_smaller_live_cache() {
    let mut pi = PlanInputs::new(vec![256; 4], 256, 1024);
    pi.min_slots = 12;
    pi.cache_off = false;
    pi.prefer_resident(8, true);
    assert_eq!(pi.cache_floor, 72);
    assert_eq!(pi.plan(1024), (vec![Place::Resident; 4], None));
    assert_eq!(pi.plan(656).1, Some(72));
    pi.max_slots = 60;
    assert_eq!(pi.plan(656).1, Some(60));
    assert_eq!(pi.plan(656).0.iter().filter(|&&p| p == Place::Host(60)).count(), 2);
}

#[test]
fn rdna4_placement_keeps_cpu_as_last_resort() {
    let mut pi = PlanInputs::new(vec![256; 4], 128, 256);
    pi.min_slots = 12;
    pi.cache_off = false;
    pi.prefer_resident(8, false);
    assert_eq!(
        pi.plan(768).0,
        vec![Place::Resident, Place::Resident, Place::Resident, Place::Host(0)]
    );
    assert_eq!(pi.plan(512).0, vec![Place::Resident, Place::Resident, Place::Host(0), Place::Cpu]);
}

#[cfg(feature = "blood")]
#[repr(C)]
struct Budget {
    device: u64,
    host: u64,
    slice_bytes: u64,
    floor: usize,
    minimum: usize,
    maximum: usize,
    verify: usize,
    disabled: u64,
}

#[cfg(feature = "blood")]
unsafe extern "C" {
    fn raptor_head_slots(total: usize, used: usize, requested: usize, explicit: bool) -> usize;
    fn raptor_affordable(planned: usize, free: u64, per_slot: u64) -> usize;
    fn raptor_host_layers(
        sizes: *const u64,
        n: usize,
        budget: u64,
        experts: usize,
        host: *mut u8,
        len: usize,
        order: *mut usize,
        count: usize,
    ) -> u64;
    fn raptor_promotions(
        sizes: *const u64,
        n: usize,
        host: *const u8,
        len: usize,
        order: *mut usize,
        count: usize,
        used: usize,
        plain: bool,
        minimum: usize,
        maximum: usize,
        floor: &mut usize,
    ) -> usize;
    fn raptor_route_layers(
        budget: &Budget,
        sizes: *const u64,
        n: usize,
        host: *const u8,
        len: usize,
        promote: *const usize,
        count: usize,
        weights: *const usize,
        n_weights: usize,
        places: *mut usize,
        n_places: usize,
    ) -> usize;
}

impl PlanInputs {
    fn new(lbytes: Vec<u64>, n_exp_total: usize, gtt_budget: u64) -> Self {
        let n_l = lbytes.len();
        #[cfg(feature = "blood")]
        let (host_set, max_expert_bytes) = {
            let mut flags = vec![0u8; n_l];
            let mut order = vec![0usize; n_l];
            let largest = crate::blood::checked(unsafe {
                raptor_host_layers(
                    lbytes.as_ptr(),
                    n_l,
                    gtt_budget,
                    n_exp_total,
                    flags.as_mut_ptr(),
                    n_l,
                    order.as_mut_ptr(),
                    n_l,
                )
            });
            (flags.into_iter().map(|flag| flag != 0).collect(), largest)
        };
        #[cfg(not(feature = "blood"))]
        let (host_set, max_expert_bytes) = {
            // Host-resident layers: the largest ones that fit the host-visible budget (the smaller rest stays in VRAM).
            let mut by_size: Vec<usize> = (0..n_l).collect();
            by_size.sort_by_key(|&i| std::cmp::Reverse(lbytes[i]));
            let (mut host_set, mut h) = (vec![false; n_l], 0u64);
            for &i in &by_size {
                if h + lbytes[i] <= gtt_budget {
                    h += lbytes[i];
                    host_set[i] = true;
                }
            }
            let max_expert_bytes = (0..n_l)
                .filter(|&i| host_set[i])
                .map(|i| lbytes[i] / n_exp_total.max(1) as u64)
                .max()
                .unwrap_or(1);
            (host_set, max_expert_bytes)
        };
        // Smallest per-layer cache worth having. Decode with the VRAM budget set just above each size (9 layers resident,
        // 31 cached, 12 GB RX 6700 XT, greedy, 120 tokens): no cache 34.5 tok/s, 8 slots 36.2, 13 slots 46.9, 18 slots
        // 49.2, 25 slots 46.9-53.9 (31 slots 53.9). The knee is near 12; it used to be 24, which dropped the cache entirely
        // for any `max_ctx` above about 20k. RAPTOR_QWEN4_MIN_SLOTS overrides it.
        let min_slots = std::env::var("RAPTOR_QWEN4_MIN_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(12);
        Self {
            lbytes,
            host_set,
            promote: Vec::new(),
            cache_floor: 0,
            priorities: Vec::new(),
            max_expert_bytes,
            gtt_budget,
            cache_off: std::env::var("RAPTOR_EXPERT_CACHE").is_ok_and(|v| v == "0"),
            min_slots,
            max_slots: 128,
        }
    }

    /// Use the actual mixed-quant slice sizes. Each promoted layer saves one
    /// staging transfer and one cache lookup. Keep space for several routing
    /// steps on every remaining layer. Never demote a resident layer to CPU.
    fn prefer_resident(&mut self, used: usize, plain: bool) {
        // This is a planning preference. Keep the lower usable minimum if
        // the live driver budget later trims the allocation.
        #[cfg(feature = "blood")]
        {
            let n = self.lbytes.len();
            self.promote.resize(n, 0);
            // Only the byte representation of the immutable bool slice is read.
            let len = crate::blood::checked(unsafe {
                raptor_promotions(
                    self.lbytes.as_ptr(),
                    n,
                    self.host_set.as_ptr().cast(),
                    self.host_set.len(),
                    self.promote.as_mut_ptr(),
                    n,
                    used,
                    plain,
                    self.min_slots,
                    self.max_slots,
                    &mut self.cache_floor,
                )
            });
            self.promote.truncate(len);
        }
        #[cfg(not(feature = "blood"))]
        {
            let steps = if plain { 9 } else { 6 };
            self.cache_floor = used.saturating_mul(steps).max(self.min_slots).min(self.max_slots);
            self.promote = (0..self.lbytes.len()).filter(|&i| self.host_set[i]).collect();
            // At equal cost, keep the final layers resident. Their less
            // concentrated routing caused more fills on both profiled workloads.
            // Ties cannot change the number of layers, slot budget or spill tier.
            self.promote.sort_by_key(|&i| (self.lbytes[i], std::cmp::Reverse(i)));
        }
    }

    // Decide before allocating the host buffers. Keep this decision stable when
    // the live budget later trims optional slots after verifier allocation.
    fn reserve_more_cache(&mut self, budget: u64, used: usize) {
        let (base, Some(slots)) = self.plan(budget) else { return };
        if slots == 0 || self.promote.is_empty() {
            return;
        }
        let promoted = self.promote.iter().take_while(|&&i| base[i] == Place::Resident).count();
        if promoted == 0 {
            return;
        }
        // Give back at most one automatically promoted layer, and only when
        // that adds at least one complete routing group per remaining cache.
        let rest = self.promote.split_off(promoted - 1);
        let (_, wider) = self.plan(budget);
        if wider.unwrap_or(0) < slots + used {
            self.promote.extend(rest);
        }
    }

    // Pool slots only among layers with the same expert byte cost. Never
    // reduce the number of full decode/verification rows that fit (up to
    // MAX_IDS). Each additional slot goes to the largest weight / next grant.
    #[cfg(not(feature = "blood"))]
    fn distribute(&self, place: &mut [Place], slots: usize) {
        let floor = self.min_slots.max(crate::expert_cache::MAX_IDS);
        if self.priorities.is_empty() || slots <= floor || slots >= self.max_slots {
            return;
        }
        let mut groups = std::collections::BTreeMap::<u64, Vec<usize>>::new();
        for (i, p) in place.iter().enumerate() {
            if matches!(p, Place::Host(_)) {
                groups.entry(self.lbytes[i]).or_default().push(i);
            }
        }
        for group in groups.values() {
            let mut grants = vec![0; group.len()];
            for _ in 0..(slots - floor) * group.len() {
                let winner = (0..group.len())
                    .filter(|&j| grants[j] < self.max_slots - floor)
                    .max_by(|&a, &b| (self.priorities[group[a]] * (grants[b] + 1)).cmp(&(self.priorities[group[b]] * (grants[a] + 1))))
                    .expect("a uniform allocation fits");
                grants[winner] += 1;
            }
            for (&i, grant) in group.iter().zip(grants) {
                place[i] = Place::Host(floor + grant);
            }
        }
    }

    /// Where each layer's routed experts live for `vram_budget` bytes of VRAM, and the cache slots per host layer of
    /// the cached plan. Preferred plan: as many layers as host memory can hold keep their experts there with a VRAM
    /// LRU cache each (routing is skewed: a 32-slot cache hit 78% and a 96-slot one 95% on a 300-token story), the
    /// rest stay fully resident; the VRAM budget is split between the two. RAPTOR_EXPERT_CACHE=0 (or too little VRAM for
    /// a useful cache) gives the older plan: resident layers first, then uncached host layers, then CPU.
    fn plan(&self, vram_budget: u64) -> (Vec<Place>, Option<usize>) {
        #[cfg(feature = "blood")]
        {
            let budget = Budget {
                device: vram_budget,
                host: self.gtt_budget,
                slice_bytes: self.max_expert_bytes,
                floor: self.cache_floor,
                minimum: self.min_slots,
                maximum: self.max_slots,
                verify: crate::expert_cache::MAX_IDS,
                disabled: u64::from(self.cache_off),
            };
            let mut codes = vec![0usize; self.lbytes.len()];
            let slots = crate::blood::checked(unsafe {
                raptor_route_layers(
                    &budget,
                    self.lbytes.as_ptr(),
                    self.lbytes.len(),
                    self.host_set.as_ptr().cast(),
                    self.host_set.len(),
                    self.promote.as_ptr(),
                    self.promote.len(),
                    self.priorities.as_ptr(),
                    self.priorities.len(),
                    codes.as_mut_ptr(),
                    codes.len(),
                )
            });
            let place = codes
                .into_iter()
                .map(|code| match code {
                    usize::MAX => Place::Resident,
                    x if x == usize::MAX - 1 => Place::Cpu,
                    n => Place::Host(n),
                })
                .collect();
            (place, (slots != usize::MAX).then_some(slots))
        }
        #[cfg(not(feature = "blood"))]
        {
            let n_l = self.lbytes.len();
            let total = self.lbytes.iter().sum::<u64>();
            if total <= vram_budget {
                return (vec![Place::Resident; n_l], None);
            }
            let mut host_set = self.host_set.clone();
            let mut n_host = host_set.iter().filter(|&&x| x).count();
            let mut resident_bytes: u64 = (0..n_l).filter(|&i| !host_set[i]).map(|i| self.lbytes[i]).sum();
            if !self.cache_off {
                for &i in &self.promote {
                    let next = resident_bytes + self.lbytes[i];
                    let cache = (n_host - 1) as u64 * self.max_expert_bytes * self.cache_floor as u64;
                    if next > vram_budget || cache > vram_budget - next {
                        break;
                    }
                    host_set[i] = false;
                    n_host -= 1;
                    resident_bytes = next;
                }
            }
            let cached_plan = {
                let left = vram_budget.saturating_sub(resident_bytes);
                let slots = if n_host > 0 {
                    (left / (n_host as u64 * self.max_expert_bytes.max(1))) as usize
                } else {
                    0
                };
                (!self.cache_off && resident_bytes <= vram_budget && slots >= self.min_slots).then(|| {
                    let fitted = slots.min(self.max_slots);
                    if fitted >= self.min_slots {
                        fitted
                    } else {
                        0
                    }
                })
            };
            let mut place = vec![Place::Cpu; n_l];
            match cached_plan {
                Some(slots) => {
                    for il in 0..n_l {
                        place[il] = if host_set[il] { Place::Host(slots) } else { Place::Resident };
                    }
                    self.distribute(&mut place, slots);
                }
                None => {
                    let (mut v, mut h) = (0u64, 0u64);
                    for il in 0..n_l {
                        place[il] = if v + self.lbytes[il] <= vram_budget {
                            v += self.lbytes[il];
                            Place::Resident
                        } else if h + self.lbytes[il] <= self.gtt_budget {
                            h += self.lbytes[il];
                            Place::Host(0)
                        } else {
                            Place::Cpu
                        };
                    }
                }
            }
            (place, cached_plan)
        }
    }
}

/// `(VRAM, host-visible bytes)` the MTP head needs: dense weights, KV and indexer caches, the selected expert cache and the
/// warm-up workspace in VRAM; its routed experts in host memory. Rollback is budgeted separately.
fn mtp_memory(m: &GgufFile, max_ctx: usize, slots: usize) -> (u64, u64) {
    let (mut dense, mut exps, mut slice) = (0u64, 0u64, 0u64);
    // Only the MTP block: a combined file also holds the main layers.
    let pfx = format!("blk.{}.", m.arch_u64("block_count").unwrap_or(1).saturating_sub(1));
    for t in m.tensors.iter().filter(|t| t.name.starts_with(&pfx)) {
        if t.name.contains("_exps.") {
            exps += t.n_bytes;
            slice += t.n_bytes / t.ne[2].max(1);
        } else {
            dense += t.n_bytes;
        }
    }
    let kv = max_ctx as u64 * MTP_KV_PER_TOK;
    (dense + kv + slots as u64 * slice + (128 << 20), exps)
}

impl Qwen4VkExec {
    fn disk_cache_regions(&self, len: usize) -> Vec<(&Buffer, usize)> {
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        let kv_bytes = len.div_ceil(raptor_kv::PAGE_TOKENS) * raptor_vk::kv_page_words(n_kv, hd) * 4;
        let mut regions = vec![(&self.b.pos3_all, len * 12)];
        for layer in &self.layers {
            if let GMixer::Full { kv, idx, .. } = &layer.mixer {
                regions.push((kv, kv_bytes));
                if let Some(indexer) = idx {
                    regions.push((&indexer.raw, len * idx_dim * 4));
                    regions.push((&indexer.pooled, (len / kpool.max(1)) * idx_dim * 4));
                }
            }
        }
        regions
    }

    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        Self::with_progress(g, max_ctx, &|_, _| {})
    }

    pub(crate) fn with_progress(g: Arc<GgufFile>, max_ctx: usize, progress: &dyn Fn(usize, usize)) -> Result<Self, EngineError> {
        let ctx = VkContext::new().map_err(be)?;
        let cpu = Qwen4Exec::new(Arc::clone(&g), max_ctx)?;
        let (n, hc, n_head, n_kv, hd, _n_rot) = cpu.dims();
        let (kh, vh, sd, k_conv) = cpu.ssm_dims();
        let (idx_heads, idx_dim, idx_top_k, idx_kpool) = cpu.idx_params();
        let _ = (idx_heads, idx_top_k);
        // attn_sparse.comp is written for head_dim 256 and 8 query heads per KV head.
        if idx_dim > 0 && (hd != 256 || n_head != 8 * n_kv) {
            return Err(EngineError::Unsupported(format!(
                "qwen4exp sparse attention supports head_dim 256 with 8 query heads per KV head (got head_dim {hd}, {n_head} heads, {n_kv} KV heads)"
            )));
        }
        let (layers_w, output_w, head_w) = cpu.weights();
        let page_words = raptor_vk::kv_page_words(n_kv, hd);
        let mut layers = Vec::with_capacity(layers_w.len());
        let mut ple_layer = None;
        // Expert placement: VRAM first (RAPTOR_QWEN4_VRAM_EXPERTS_MB, default 6500), then host-visible GTT; layers
        // that fit in neither keep their routed experts on the CPU.
        let pb = crate::qwen4_vk_batch_for(ctx.vram_bytes());
        // Sequence buffers padded by a prefill chunk (`cap + pb`) are padded for the biggest chunk used, the lent one
        // included, so a lend never has to resize them.
        let pb_lend = qwen4_pb_lend(pb);
        let pb_pad = pb.max(pb_lend);
        let plan = crate::qwen4_exec::Qwen4Mem::from_gguf(&g, pb);
        let tel = crate::gpu_mem::amd_telemetry(&ctx);
        let direct_host = direct_host_experts(&ctx, tel.as_ref());
        let env_mb = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok()).map(|v| v << 20);
        // MTP head: a sibling `mtp-<model>.gguf` (or RAPTOR_MTP_FROM). Its experts take host-visible memory and its dense
        // weights, KV, expert cache and the verify snapshots VRAM, so both budgets shrink by that much.
        // Reserve the configured maximum. Each decode step can verify fewer rows.
        let mtp_file = if std::env::var_os("RAPTOR_DISABLE_MTP").is_some() || std::env::var("RAPTOR_QWEN4_MTP").is_ok_and(|v| v == "0") {
            None
        } else {
            find_mtp_file(&g)
                .and_then(|p| GgufFile::open(p).ok())
                .map(Arc::new)
                .filter(|m| cpu.load_mtp(m).is_some())
        };
        // Growth: the KV and indexer caches start at `cap` tokens (not `max_ctx`) and are reallocated when a request reaches
        // further (`grow`); see docs/DESIGN-kv-grow.md. RAPTOR_QWEN4_GROW=0 allocates `max_ctx` up front as before,
        // RAPTOR_QWEN4_CAP0 sets the first capacity (tests use a small one to force tier crossings).
        let grow_off = std::env::var("RAPTOR_QWEN4_GROW").is_ok_and(|v| v == "0") || tel.as_ref().is_some_and(|t| t.is_apu());
        let cap = if grow_off {
            max_ctx
        } else {
            std::env::var("RAPTOR_QWEN4_CAP0")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(16384)
                .clamp(256, max_ctx.max(256))
                .min(max_ctx)
        };
        let n_pages = cap.div_ceil(16) + 1;
        let mtp_cap0 = MTP_CAP0.min(max_ctx.max(256));
        let (n_exp_total, n_used) = cpu.n_expert_used();
        let head_override = std::env::var("RAPTOR_QWEN4_MTP_CACHE").ok().and_then(|s| s.parse::<usize>().ok());
        let head_slots = head_cache_slots(
            n_exp_total,
            n_used,
            head_override.or_else(|| (!crate::draft_gate::automatic()).then_some(48)),
        );
        let (mtp_base_vram, mtp_gtt) = mtp_file.as_ref().map_or((0, 0), |m| mtp_memory(m, 0, head_slots));
        let mtp_kv_fixed = if mtp_file.is_some() { mtp_cap0 as u64 * MTP_KV_PER_TOK } else { 0 };
        // Account for rollback buffers in every tier, including later growth
        // and shrink. Reserve the actual buffers before the optional LRU slots.
        // Without a native head the engine reserves the executor's three
        // rollback slots for prompt lookup, which can be enabled at runtime.
        let verify_depth = if mtp_file.is_some() { crate::engine::mtp_draft_depth() } else { 3 };
        let block_rows = crate::lookup::block_rows().min(pb);
        let verify_bytes = {
            let linear = layers_w.iter().filter(|l| matches!(l.mixer, Mixer::Linear { .. })).count();
            let state = (k_conv - 1) * (2 * kh + vh) * sd + vh * sd * sd;
            let hist = cpu.ple_params().map_or(0, |(k, d, _)| (k - 1) * d * hc * n);
            4 * (linear * state * verify_depth + hist + (verify_depth + 1).max(block_rows) * (output_w.info.ne[1] as usize + 1)) as u64
        };
        let mtp_vram = mtp_base_vram + mtp_kv_fixed + verify_bytes;
        // VRAM left for routed experts when the caches hold `cap` tokens: free VRAM at load minus the dense weights,
        // scratch, one staging layer, the KV/indexer caches for `cap`, the MTP head's fixed-window caches and a margin.
        let vk_vram = ctx.vram_bytes();
        let vk_free = dgpu_free(&ctx);
        let budget_for: Box<dyn Fn(usize) -> u64 + Send + Sync> = match env_mb("RAPTOR_QWEN4_VRAM_EXPERTS_MB") {
            Some(v) => Box::new(move |_| v),
            None => match (&plan, &tel) {
                // On an APU, VRAM and GTT are the same physical RAM: skip a separate VRAM expert cache
                // so GTT isn't double-counted and place GPU-accessible experts via `gtt_budget` below.
                (_, Some(t)) if t.is_apu() => Box::new(|_| 0),
                (Some(p), Some(t)) => {
                    let free = t.vram_total_bytes.saturating_sub(t.vram_used_bytes);
                    let fixed = (512 << 20) + crate::qwen4_exec::Qwen4Mem::vision_reserve(&g) + p.min_resident() + mtp_vram;
                    let page = p.page_bytes;
                    Box::new(move |c| free.saturating_sub(fixed + (c as u64 / 16 + 1) * page))
                }
                // Not an amdgpu device (NVIDIA / Intel, Windows): the driver's memory budget, else Vulkan's
                // DEVICE_LOCAL heap less a 768 MiB desktop reserve.
                (Some(p), None) if vk_vram > 0 => {
                    // With the driver's figure the same 512 MiB margin as on amdgpu. With the heap fallback 256 MiB:
                    // that keeps every expert resident through the 128K tier on a big card (the KV/indexer term below
                    // otherwise squeezes the budget under the expert total).
                    let (free, margin) = match vk_free {
                        Some(f) => (f, 512u64 << 20),
                        None => (vk_vram.saturating_sub(768 << 20), 256 << 20),
                    };
                    let fixed = margin + crate::qwen4_exec::Qwen4Mem::vision_reserve(&g) + p.min_resident() + mtp_vram;
                    let page = p.page_bytes;
                    Box::new(move |c| free.saturating_sub(fixed + (c as u64 / 16 + 1) * page))
                }
                _ => Box::new(|_| 6500 << 20),
            },
        };
        // The second staging set (prefill copy overlap) comes out of the expert budget, needed only when some experts
        // end up in host memory.
        let stage2_bytes = match &plan {
            Some(p) if crate::qwen4_exec::qwen4_stage_overlap() && ctx.has_copy_queue() => p.expert_layer,
            _ => 0,
        };
        // Near max context the budget can be smaller than the set: then there is none and the experts keep what is left.
        let raw: Arc<dyn Fn(usize) -> u64 + Send + Sync> = Arc::from(budget_for);
        type Room = Box<dyn Fn(usize) -> bool + Send + Sync>;
        let (budget_for, stage2_room): (Box<dyn Fn(usize) -> u64 + Send + Sync>, Room) = match (&plan, stage2_bytes) {
            (Some(p), s2) if s2 > 0 => {
                let all = p.experts;
                let (r1, r2) = (Arc::clone(&raw), raw);
                (
                    Box::new(move |c| {
                        let b = r1(c);
                        if b >= all || b < s2 {
                            b
                        } else {
                            b - s2
                        }
                    }),
                    Box::new(move |c| {
                        let b = r2(c);
                        b < all && b >= s2
                    }),
                )
            }
            _ => (Box::new(move |c| raw(c)), Box::new(|_| false)),
        };
        let room2 = stage2_room(cap);
        let vram_budget = budget_for(cap);
        let gtt_budget = env_mb("RAPTOR_QWEN4_GTT_EXPERTS_MB").unwrap_or_else(|| match (&plan, &tel) {
            (Some(p), Some(t)) if t.is_apu() => {
                let raw_extra = if crate::qwen4_exec::qwen4_raw_in_gtt() {
                    p.raw_page_bytes
                } else {
                    0
                };
                let ctx = (cap as u64 / 16 + 1) * (p.page_bytes + raw_extra);
                t.effective_free_bytes().saturating_sub(
                    (512 << 20) + crate::qwen4_exec::Qwen4Mem::vision_reserve(&g) + p.min_resident() + ctx + mtp_vram + mtp_gtt,
                )
            }
            (Some(p), Some(t)) if t.gtt_total_bytes > 0 => {
                let raw_gtt = if crate::qwen4_exec::qwen4_raw_in_gtt() {
                    (cap as u64 / 16 + 1) * p.raw_page_bytes
                } else {
                    0
                };
                t.gtt_total_bytes
                    .saturating_sub(t.gtt_used_bytes)
                    .saturating_sub((512 << 20) + mtp_gtt + raw_gtt)
            }
            (_, Some(t)) if t.gtt_total_bytes > 0 => t
                .gtt_total_bytes
                .saturating_sub(t.gtt_used_bytes)
                .saturating_sub((512 << 20) + mtp_gtt),
            _ => crate::gpu_mem::clamp_to_host(14500 << 20),
        });
        let n_l = layers_w.len();
        let mut pi = PlanInputs::new(
            layers_w
                .iter()
                .map(|l| l.ffn.gate_exps.info.n_bytes + l.ffn.up_exps.info.n_bytes + l.ffn.down_exps.info.n_bytes)
                .collect(),
            n_exp_total,
            gtt_budget,
        );
        pi.min_slots = pi.min_slots.max(n_used);
        let gpu = ctx.device_name();
        let auto_rdna4 = !ctx.is_integrated()
            && (gpu.contains("RX 90") || gpu.to_ascii_lowercase().contains("gfx12"))
            && env_mb("RAPTOR_QWEN4_GTT_EXPERTS_MB").is_none()
            && env_mb("RAPTOR_QWEN4_VRAM_EXPERTS_MB").is_none()
            && !std::env::var("RAPTOR_QWEN4_AUTO_PLACE").is_ok_and(|s| s == "0");
        let plain_rdna4 =
            auto_rdna4 && std::env::var_os("RAPTOR_DISABLE_MTP").is_some() && std::env::var("RAPTOR_PROMPT_LOOKUP").is_ok_and(|s| s == "0");
        if auto_rdna4 {
            pi.prefer_resident(n_used, plain_rdna4);
        }
        // Fixed-reservation diagnostics may only lower the cache ceiling.
        // Apply after placement preferences and before the final live-budget check.
        if let Some(cap) = std::env::var("RAPTOR_CACHE_CEILING")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= pi.min_slots)
        {
            pi.max_slots = pi.max_slots.min(cap);
        }
        if auto_rdna4 && std::env::var("RAPTOR_CACHE_BALANCE").is_ok_and(|s| s == "1") {
            pi.reserve_more_cache(vram_budget, n_used);
        }
        if let Ok(profile) = std::env::var("RAPTOR_CACHE_PRIORITIES") {
            match cache_priorities(&profile, n_l) {
                Some(weights) => pi.priorities = weights,
                None => eprintln!("raptor: ignoring invalid RAPTOR_CACHE_PRIORITIES (expected {n_l} scores in 50..=150)"),
            }
        }
        let n_host = pi.host_set.iter().filter(|&&x| x).count();
        let (mut place, cached_plan) = pi.plan(vram_budget);
        let defer_cache = cached_plan.is_some();
        if defer_cache {
            for pl in &mut place {
                if matches!(pl, Place::Host(_)) {
                    *pl = Place::Host(0);
                }
            }
        }
        eprintln!(
            "raptor: qwen4exp expert budgets: VRAM {} MiB, host-visible {} MiB; {n_host} of {n_l} layers fit host memory",
            vram_budget >> 20,
            gtt_budget >> 20
        );
        if cap < max_ctx {
            eprintln!("raptor: qwen4exp KV capacity {cap} of {max_ctx} tokens (grows on demand)");
        }
        let (mut vram_used, mut gtt_used) = (0u64, 0u64);
        let (mut n_vram, mut n_gtt, mut n_cpu) = (0usize, 0usize, 0usize);
        // Staging must fit the largest host-resident layer (mixed-quant GGUFs differ per layer).
        let mut stage_max = [0u64; 3];
        let mut layer_loads = Vec::new();
        for (il, l) in layers_w.iter().enumerate() {
            let mut timer = crate::engine::profile::LayerTimer::begin(&mut layer_loads, true, layers_w.len(), progress);
            if l.ple.is_some() {
                ple_layer = Some(il);
            }
            let mixer = match &l.mixer {
                Mixer::Linear {
                    qkvz,
                    conv1d,
                    dt_bias,
                    a,
                    beta_alpha,
                    norm,
                    out,
                } => {
                    let conv_ch = 2 * kh * sd + vh * sd;
                    GMixer::Linear {
                        qkvz: upload_mat(&ctx, &g, qkvz)?,
                        ba: upload_mat(&ctx, &g, beta_alpha)?,
                        out: upload_mat(&ctx, &g, out)?,
                        conv_w: upload_f32(&ctx, conv1d)?,
                        dt_bias: upload_f32(&ctx, dt_bias)?,
                        a: upload_f32(&ctx, a)?,
                        norm: upload_f32(&ctx, norm)?,
                        conv_state: zeros(&ctx, conv_ch * (k_conv - 1))?,
                        ssm_state: zeros(&ctx, vh * sd * sd)?,
                    }
                }
                Mixer::Full {
                    q,
                    k,
                    v,
                    q_norm,
                    k_norm,
                    o,
                    idx,
                } => GMixer::Full {
                    q: upload_mat(&ctx, &g, q)?,
                    k: upload_mat(&ctx, &g, k)?,
                    v: upload_mat(&ctx, &g, v)?,
                    o: upload_mat(&ctx, &g, o)?,
                    q_norm: upload_f32(&ctx, q_norm)?,
                    k_norm: upload_f32(&ctx, k_norm)?,
                    kv: ctx.create_device_buffer(((n_pages * page_words) as u64 * 4).max(16)).map_err(be)?,
                    idx: match idx {
                        Some(w) => Some(GIdx {
                            q_proj: upload_mat(&ctx, &g, &w.q_proj)?,
                            k_proj: upload_mat(&ctx, &g, &w.k_proj)?,
                            q_norm: upload_f32(&ctx, &w.q_norm)?,
                            k_norm: upload_f32(&ctx, &w.k_norm)?,
                            raw: zeros_idx_raw(&ctx, (cap + pb_pad) * idx_dim)?,
                            pooled: zeros(&ctx, (cap / idx_kpool.max(1) + 8) * idx_dim)?,
                        }),
                        None => None,
                    },
                },
            };
            let f = &l.ffn;
            let sg = {
                let buf = upload_f32(&ctx, &f.gate_sh_inp)?;
                GMat {
                    buf,
                    ty: WType::F32,
                    k: f.gate_sh_inp.len() as u32,
                    m: 1,
                    row_bytes: f.gate_sh_inp.len() as u64 * 4,
                }
            };
            let bytes = f.gate_exps.info.n_bytes + f.up_exps.info.n_bytes + f.down_exps.info.n_bytes;
            let exp = build_exp(&ctx, &g, [&f.gate_exps, &f.up_exps, &f.down_exps], place[il], n_exp_total)?;
            timer.cpu_work = exp.is_none();
            match &exp {
                None => n_cpu += 1,
                Some(e) if e.in_gtt => {
                    gtt_used += bytes;
                    n_gtt += 1;
                    for (m, t) in stage_max.iter_mut().zip([&f.gate_exps, &f.up_exps, &f.down_exps]) {
                        *m = (*m).max(t.info.n_bytes);
                    }
                }
                Some(_) => {
                    vram_used += bytes;
                    n_vram += 1;
                }
            }
            let ple = match &l.ple {
                Some(p) => Some(GPle {
                    key: upload_mat(&ctx, &g, &p.key)?,
                    value: upload_mat(&ctx, &g, &p.value)?,
                    norm_key: upload_f32(&ctx, &p.norm_key)?,
                    norm_query: upload_f32(&ctx, &p.norm_query)?,
                    norm_conv: upload_f32(&ctx, &p.norm_conv)?,
                    conv: upload_f32(&ctx, &p.conv)?,
                }),
                None => None,
            };
            layers.push(GLayer {
                ple,
                exp,
                hc_attn: upload_hc(&ctx, &g, &l.hc_attn)?,
                hc_ffn: upload_hc(&ctx, &g, &l.hc_ffn)?,
                mixer,
                router: upload_mat(&ctx, &g, &f.router)?,
                gate_sh: upload_mat(&ctx, &g, &f.gate_sh)?,
                up_sh: upload_mat(&ctx, &g, &f.up_sh)?,
                down_sh: upload_mat(&ctx, &g, &f.down_sh)?,
                sg,
            });
        }
        let head = upload_hc(&ctx, &g, head_w)?;
        let output = upload_mat(&ctx, &g, output_w)?;
        let uploaded = ctx.device_buffer_bytes();
        let n_vocab = output.m as usize;
        let pt: Vec<u32> = (0..n_pages as u32).collect();
        let pt_buf = ctx.create_device_buffer((n_pages * 4).max(16) as u64).map_err(be)?;
        ctx.upload(&pt_buf, 0, bytemuck::cast_slice(&pt)).map_err(be)?;
        let q_dim = n_head * hd;
        let conv_ch = 2 * kh * sd + vh * sd;
        let n_exp = n_exp_total;
        let p = pb;
        let (ple_kern, ple_dil, ple_dim) = cpu.ple_params().unwrap_or((1, 1, 0));
        let ple_hist_rows = (ple_kern - 1) * ple_dil;
        // Scratch widths follow the model instead of the 35B-A3B constants.
        let hc_out = layers.iter().flat_map(|l| [l.hc_attn.down.m, l.hc_ffn.down.m]).max().unwrap_or(0) as usize;
        let n_ff_sh = layers.iter().map(|l| l.gate_sh.m as usize).max().unwrap_or(0);
        let n_ff_exp = layers_w.iter().map(|l| l.ffn.gate_exps.info.ne[1] as usize).max().unwrap_or(0);
        let bd = BufDims {
            n,
            hc,
            q_dim,
            conv_ch,
            vh_sd: vh * sd,
            vh,
            kv_dim: n_kv * hd,
            n_exp,
            n_used,
            ple_dim,
            ple_hist_rows,
            hc_out,
            n_ff_sh,
            n_ff_exp,
            idx_dim,
            idx_heads,
            idx_top_k,
            idx_kpool,
            n_vocab,
        };
        let b = make_bufs(&ctx, &bd, p, cap, pb_pad, pt_buf)?;
        let stage = if n_gtt > 0 && !direct_host {
            let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
            Some([mk(stage_max[0])?, mk(stage_max[1])?, mk(stage_max[2])?])
        } else {
            None
        };
        let stage2 = if room2 && n_gtt > 0 && n_cpu == 0 && !direct_host {
            let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
            Some([mk(stage_max[0])?, mk(stage_max[1])?, mk(stage_max[2])?])
        } else {
            None
        };
        let trace = match std::env::var("RAPTOR_QWEN4_TRACE") {
            // The trace buffer holds 8 expert ids for each of up to 64 layers (the MTP block included).
            Ok(_) if n_used != 8 || layers.len() + 1 > 64 => {
                eprintln!("raptor: RAPTOR_QWEN4_TRACE needs 8 experts per token and at most 63 layers; ignored");
                None
            }
            Ok(path) => Some((
                zeros(&ctx, 64 * 8)?,
                std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| EngineError::Backend(e.to_string()))?),
            )),
            Err(_) => None,
        };
        let mut ex = Self {
            graph: graph::Graph::default(),
            fixed_weights: 0,
            request_control: None,
            cpu,
            ctx,
            layer_loads,
            layers,
            head,
            output,
            b,
            stage,
            stage2,
            keep_staged: std::env::var("RAPTOR_QWEN4_KEEP_STAGED").is_ok_and(|v| v == "1"),
            staged_layers: [None; 2],
            direct_host,
            plain_rdna4,
            max_ctx,
            cap,
            pb,
            pb_base: pb,
            pb_lend,
            pb_pad,
            lent: 0,
            bd,
            cap_base: cap,
            shrink_on: !grow_off && !std::env::var("RAPTOR_QWEN4_SHRINK").is_ok_and(|v| v == "0"),
            gguf: Arc::clone(&g),
            gs: GrowState {
                budget: budget_for,
                stage2_room,
                room2,
                pi,
                place: place.clone(),
            },
            delta: 0,
            prof: std::env::var_os("RAPTOR_QWEN4_PROF").map(|_| ([0.0; 8], 0)),
            trace,
            chunk_mrope: false,
            chunk_rope0: 0,
            logits: vec![0.0; n_vocab],
            hidden: vec![0.0; n],
            ple_layer,
            mtp: None,
            ver: None,
            ver_cap: 3,
            block_rows,
            replay_block: None,
            vbt: 0,
            vlogits_out: false,
            vout: (Vec::new(), Vec::new(), Vec::new()),
            want_h: false,
            h_last: Vec::new(),
            collect_from: None,
            collected: Vec::new(),
            pending_mtp_warm: Vec::new(),
            ple_conv: (ple_kern as u32, ple_dil as u32),
            n_vocab,
            slots: Vec::new(),
            parked: Vec::new(),
            seq_gtt: false,
            rows: Vec::new(),
            row_scratch: Vec::new(),
            row_logits_buf: None,
            row_logits: Vec::new(),
            scratch_cap: cap,
        };
        // The model upload precedes scratch allocation. Separate the growing sequence
        // caches and movable expert weights to account for later changes in placement.
        ex.fixed_weights = uploaded.saturating_sub(ex.context_bytes() + ex.expert_bytes());
        if let Some(m) = &mtp_file {
            // Give the target priority. In a tight live budget shrink only the optional
            // head cache before sacrificing a full verification group on every spilled layer.
            let per_slot = gtt_used.div_ceil(n_exp_total.max(1) as u64);
            let mut slots = head_slots;
            if head_override.is_none() && defer_cache && crate::draft_gate::automatic() {
                if let Some(free) = dgpu_free(&ex.ctx) {
                    let (base, _) = mtp_memory(m, mtp_cap0, 0);
                    let slice = (mtp_base_vram + mtp_kv_fixed).saturating_sub(base) / head_slots.max(1) as u64;
                    let target = per_slot * (n_used * (1 + verify_depth)) as u64;
                    let available = free.saturating_sub(verify_bytes + base + target);
                    slots = affordable_slots(head_slots, available, slice);
                    if slots < n_used {
                        slots = 0;
                    }
                }
            }
            match ex.attach_mtp(m, slots) {
                Ok(()) => eprintln!("raptor: qwen4exp MTP head attached ({})", m.path.display()),
                Err(e) => eprintln!("raptor: qwen4exp MTP head not usable: {e}"),
            }
        }
        if defer_cache {
            // Driver budgets can be smaller than the estimate, especially on
            // display GPUs. Host copies remain usable even with zero slots.
            ex.ver_cap = if ex.mtp.is_some() { verify_depth } else { ex.max_verify_drafts() };
            if let Err(e) = ex.ensure_ver(ex.ver_cap) {
                eprintln!("raptor: qwen4exp deferring expert caches after verification allocation failed: {e}");
                ex.gs.pi.max_slots = 0;
            }
            if let Some(free) = dgpu_free(&ex.ctx) {
                let per_slot = gtt_used.div_ceil(n_exp_total.max(1) as u64);
                ex.gs.pi.max_slots = affordable_slots(ex.gs.pi.max_slots, free, per_slot);
            }
            ex.replan(vram_budget)?;
        }
        let caches = ex.layers.iter().filter_map(|l| l.exp.as_ref()?.cache.as_ref());
        let slots = caches.clone().map(|c| c.slots).min().unwrap_or(0);
        if !ex.gs.pi.priorities.is_empty() {
            let sizes: Vec<_> = ex
                .layers
                .iter()
                .map(|l| l.exp.as_ref().and_then(|e| e.cache.as_ref()).map_or(0, |c| c.slots))
                .collect();
            eprintln!("raptor: qwen4exp layer cache slots: {sizes:?}");
        }
        let n_cached = caches.count();
        eprintln!(
            "raptor: qwen4exp experts: {n_vram} layers in VRAM ({} MiB), {n_gtt} in host memory ({} MiB, {n_cached} with a VRAM cache of {slots} experts), {n_cpu} on the CPU",
            vram_used >> 20,
            gtt_used >> 20,
        );
        Ok(ex)
    }

    /// The capacity tier that holds `need` tokens: the first capacity doubled until it fits, at most `max_ctx`.
    fn tier_for(&self, need: usize) -> usize {
        let mut c = self.tier_base().max(256);
        while c < need {
            c *= 2;
        }
        c.min(self.max_ctx)
    }

    /// First capacity of the working set's tiers: while slots hold sequences, sets grow from the small slot base
    /// (each sequence pays only for its own length) instead of the solo `cap_base`.
    fn tier_base(&self) -> usize {
        if self.slot_mode() {
            slot_cap0().min(self.cap_base)
        } else {
            self.cap_base
        }
    }

    /// True while any multi-slot sequence state is allocated.
    fn slot_mode(&self) -> bool {
        self.slots.iter().any(Option::is_some)
    }

    /// Makes room for `need` tokens (a request reached past the capacity): `grow` to the next tier.
    fn ensure_cap(&mut self, need: usize) -> Result<(), EngineError> {
        if need <= self.cap || self.cap >= self.max_ctx {
            return Ok(());
        }
        self.grow(self.tier_for(need))
    }

    /// Gives VRAM back after a long request: moves to the smaller capacity `new_cap` and the expert placement a fresh load
    /// with that context would choose. Only for a request that reuses nothing in the caches (their contents are dropped).
    fn shrink(&mut self, new_cap: usize) -> Result<(), EngineError> {
        let t0 = std::time::Instant::now();
        let old_cap = self.cap;
        // Reset first: if anything below fails, the next `ensure_cap` rebuilds every buffer for the tier it needs.
        self.cap = 256;
        self.resize_buffers(new_cap)?;
        self.cap = new_cap;
        // Other programs may have taken VRAM since load: never plan past what is free now. The driver releases freed
        // buffers lazily, so wait (up to 3 s) for the telemetry to show the memory just given back.
        let plan_budget = self.plan_budget(new_cap);
        self.gs.room2 = (self.gs.stage2_room)(new_cap);
        let mut budget = plan_budget;
        let held: u64 = (0..self.gs.place.len()).map(|il| self.held_vram(self.gs.place[il], il)).sum();
        for _ in 0..30 {
            let Some(free) = dgpu_free(&self.ctx) else {
                break;
            };
            let live = (held + free).saturating_sub(512 << 20);
            budget = plan_budget.min(live);
            if live >= plan_budget {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        self.replan(budget)?;
        self.log_capacity(old_cap, t0);
        Ok(())
    }

    /// VRAM the expert placement may use at capacity `cap`: the load-time plan's budget less what is lent to a bigger
    /// prefill chunk right now.
    fn plan_budget(&self, cap: usize) -> u64 {
        (self.gs.budget)(cap).saturating_sub(self.lent)
    }

    /// Activation scratch of prefill chunks of `p` tokens, as the load-time plan counts it.
    fn scratch_bytes(&self, p: usize) -> u64 {
        crate::qwen4_exec::Qwen4Mem::from_gguf(&self.gguf, p).map_or(0, |m| m.scratch)
    }

    /// A prompt of `n` tokens that needs fewer chunks at `pb_lend` borrows the bigger chunk's scratch from the expert
    /// caches: they shrink (every layer keeps its kind, so no weights move) and the chunk-sized buffers are rebuilt;
    /// `unlend` reverses both at the first short call after the prompt. Long prompts then stream the host-resident experts over PCIe fewer
    /// times, without the bigger scratch costing decode its cache all the time. Returns whether it lent.
    fn lend_for(&mut self, n: usize) -> Result<bool, EngineError> {
        let big = self.pb_lend;
        // Lending and giving back take ~0.4 s together on a 12 GB card; a chunk saved is ~0.3 s. Once lent, the bigger
        // chunk stays until a call of at most one normal chunk (decode, verify, slot steps: `run_inputs`), so the
        // segments one long prompt arrives in (snapshot points) share one lend.
        if self.lent > 0 {
            return Ok(true);
        }
        if big <= self.pb || n.div_ceil(self.pb) < n.div_ceil(big) + 2 || self.slot_mode() {
            return Ok(false);
        }
        if self.gs.place.iter().all(|p| *p == Place::Resident) {
            return Ok(false); // nothing streams over PCIe: a bigger chunk gains little
        }
        let extra = self.scratch_bytes(big).saturating_sub(self.scratch_bytes(self.pb));
        let budget = self.plan_budget(self.cap).saturating_sub(extra);
        let (target, slots) = self.gs.pi.plan(budget);
        let only_caches = slots.is_some()
            && target.iter().zip(&self.gs.place).all(|(t, c)| match (t, c) {
                (Place::Host(a), Place::Host(b)) => a <= b,
                (a, b) => a == b,
            });
        if !only_caches {
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        self.lent = extra;
        if let Err(e) = self.replan(budget).and_then(|()| self.rebuild_chunk_bufs(big)) {
            eprintln!(
                "raptor: qwen4exp could not lend {} MiB of expert cache to {big}-token prefill chunks: {e}",
                extra >> 20
            );
            self.unlend()?;
            return Ok(false);
        }
        if std::env::var_os("RAPTOR_QWEN4_PROF").is_some() {
            eprintln!(
                "raptor: qwen4exp prefill chunk {} -> {big} tokens for {n} tokens ({} MiB from the expert caches, {:.0} ms)",
                self.pb_base,
                extra >> 20,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(true)
    }

    /// Gives the lent VRAM back: the normal chunk scratch, then the expert caches as planned for the capacity. A no-op
    /// when nothing is lent.
    fn unlend(&mut self) -> Result<(), EngineError> {
        if self.lent == 0 && self.pb == self.pb_base {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let free0 = dgpu_free(&self.ctx);
        let freed = self.scratch_bytes(self.pb).saturating_sub(self.scratch_bytes(self.pb_base));
        self.rebuild_chunk_bufs(self.pb_base)?;
        self.lent = 0;
        // The driver may release freed buffers lazily, and on amdgpu caches allocated before the scratch's memory shows
        // as free would push other buffers out of VRAM rather than fail. Wait (up to 1 s) until the free figure has grown
        // by most of what was freed; on RADV it already has (0 polls measured).
        let mut waited = 0;
        if let Some(f0) = free0 {
            while waited < 40 && dgpu_free(&self.ctx).is_some_and(|f| f < f0 + freed * 3 / 4) {
                std::thread::sleep(std::time::Duration::from_millis(25));
                waited += 1;
            }
        }
        let t_wait = t0.elapsed().as_secs_f64() * 1e3;
        // Never past what is free now (other programs may have taken VRAM meanwhile).
        let plan_budget = self.plan_budget(self.cap);
        let held: u64 = (0..self.gs.place.len()).map(|il| self.held_vram(self.gs.place[il], il)).sum();
        let budget = dgpu_free(&self.ctx).map_or(plan_budget, |free| plan_budget.min((held + free).saturating_sub(512 << 20)));
        self.replan(budget)?;
        if std::env::var_os("RAPTOR_QWEN4_PROF").is_some() {
            eprintln!(
                "raptor: qwen4exp expert caches restored in {:.0} ms (scratch + wait {t_wait:.0} ms, {waited} polls; budget {} of {} MiB)",
                t0.elapsed().as_secs_f64() * 1e3,
                budget >> 20,
                plan_budget >> 20
            );
        }
        Ok(())
    }

    /// Rebuilds the chunk-sized scratch for chunks of `p` tokens, keeping the sequence buffers in it. The old scratch is
    /// freed before the new one is made, so the two never coexist; if the new one does not fit, the old size is rebuilt.
    fn rebuild_chunk_bufs(&mut self, p: usize) -> Result<(), EngineError> {
        if p == self.pb {
            return Ok(());
        }
        let ctx = Arc::clone(&self.ctx);
        let tiny = make_bufs(&ctx, &self.bd, 1, 0, 0, zeros(&ctx, 4)?)?;
        let keep = {
            let old = std::mem::replace(&mut self.b, tiny);
            let Bufs {
                ple_hist,
                ple_tmp,
                pos3_all,
                idx_score,
                logits,
                pt,
                factors,
                ..
            } = old;
            (ple_hist, ple_tmp, pos3_all, idx_score, logits, pt, factors)
        };
        let (nb, p) = match make_bufs(&ctx, &self.bd, p, 0, 0, zeros(&ctx, 4)?) {
            Ok(b) => (b, p),
            Err(e) if p != self.pb => {
                eprintln!("raptor: qwen4exp {p}-token prefill scratch did not fit ({e}); keeping {}", self.pb);
                (make_bufs(&ctx, &self.bd, self.pb, 0, 0, zeros(&ctx, 4)?)?, self.pb)
            }
            Err(e) => return Err(e),
        };
        let mut nb = nb;
        (nb.ple_hist, nb.ple_tmp, nb.pos3_all, nb.idx_score, nb.logits, nb.pt, nb.factors) = keep;
        self.b = nb;
        self.pb = p;
        Ok(())
    }

    fn expert_bytes(&self) -> u64 {
        self.gs.place.iter().enumerate().map(|(i, &p)| self.held_vram(p, i)).sum()
    }

    fn context_bytes(&self) -> u64 {
        let state = |a: &Buffer, b: &Buffer| a.device_size() + b.device_size();
        let mut total: u64 = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                GMixer::Full { kv, idx, .. } => kv.device_size() + idx.as_ref().map_or(0, |i| state(&i.raw, &i.pooled)),
                GMixer::Linear { conv_state, ssm_state, .. } => state(conv_state, ssm_state),
            })
            .sum();
        for slot in self.slots.iter().flatten() {
            for (kv, idx) in &slot.full {
                total += kv.device_size() + idx.as_ref().map_or(0, |(a, b)| state(a, b));
            }
            for (a, b) in &slot.lin {
                total += state(a, b);
            }
        }
        total
    }

    fn held_vram(&self, p: Place, il: usize) -> u64 {
        let n_exp = self.cpu.n_expert_used().0.max(1) as u64;
        match p {
            Place::Resident => self.gs.pi.lbytes[il],
            Place::Host(s) => s as u64 * self.gs.pi.lbytes[il] / n_exp,
            Place::Cpu => 0,
        }
    }

    /// Raises the token capacity of the KV, indexer and MTP caches to `new_cap`. The expert placement is first re-planned
    /// for the VRAM the caches will take (caches shrink, resident layers move to host memory or the CPU, never the other
    /// way), then each buffer is reallocated and copied one at a time so a layer's old and new copy never coexist with
    /// another's. A failure leaves `cap` unchanged and every buffer valid.
    fn grow(&mut self, new_cap: usize) -> Result<(), EngineError> {
        let t0 = std::time::Instant::now();
        let old_cap = self.cap;
        if self.slot_mode() {
            // Other sequences' caches hold VRAM the expert plan does not know about: never re-plan the experts here
            // (a smaller capacity's plan would move experts into VRAM), only resize this sequence's own caches, in
            // GTT when VRAM is full. amdgpu often grants a VRAM allocation past what is free by evicting other buffers
            // (the experts), so check the telemetry first rather than waiting for an allocation to fail.
            if !self.seq_gtt && !vram_fits(&self.ctx, self.seq_vram_bytes(new_cap).saturating_sub(self.seq_vram_bytes(old_cap))) {
                eprintln!("raptor: qwen4exp request caches move to GTT at {new_cap} tokens (VRAM full): attention will be slower");
                self.seq_gtt = true;
            }
            if let Err(e) = self.resize_buffers(new_cap) {
                if self.seq_gtt {
                    return Err(e);
                }
                self.seq_gtt = true;
                self.resize_buffers(new_cap)?;
            }
            self.cap = new_cap;
            if new_cap > slot_cap0() * 4 {
                self.log_capacity(old_cap, t0);
            }
            return Ok(());
        }
        // Physical check (the plan's budget keeps a margin; this stops an over-large limit from losing the device).
        let free_now = match crate::gpu_mem::amd_telemetry(&self.ctx) {
            Some(t) => Some(t.vram_total_bytes.saturating_sub(t.vram_used_bytes)),
            None => dgpu_free(&self.ctx),
        };
        if let (Some(p), Some(free_now)) = (crate::qwen4_exec::Qwen4Mem::from_gguf(&self.gguf, self.pb), free_now) {
            let delta_pages = (new_cap.div_ceil(16) - old_cap.div_ceil(16)) as u64;
            let delta = delta_pages * p.page_bytes + (new_cap - old_cap) as u64 * 12;
            let freed = self.replan_gain(self.plan_budget(new_cap));
            let free = free_now + freed;
            if free < delta + (96 << 20) {
                return Err(EngineError::Backend(format!(
                    "a {new_cap}-token context needs {} MiB more VRAM than is free ({} MiB, with every expert cache given up)",
                    delta >> 20,
                    free >> 20
                )));
            }
        }
        // First try the planned budget (experts resident when it fits). If the physical
        // allocations do not fit, retry with a partial-resident plan: cache_off forces
        // first-fit placement (layers resident in order until the budget is spent, the
        // rest host-streamed without cache), which frees VRAM a layer at a time while
        // keeping almost every layer resident - instead of the cached plan's cliff to
        // zero resident. Budget steps down 256MiB from just under the expert total.
        // regrow() is idempotent at equal sizes, so retries after a partial resize converge.
        let mut budget = self.plan_budget(new_cap);
        self.gs.room2 = (self.gs.stage2_room)(new_cap);
        let total_experts: u64 = self.gs.pi.lbytes.iter().sum();
        let saved_cache_off = self.gs.pi.cache_off;
        let mut attempt = 0;
        let result = loop {
            match self.replan(budget).and_then(|()| self.resize_buffers(new_cap)) {
                Ok(()) => break Ok(()),
                Err(e) => {
                    if attempt >= 7 {
                        break Err(e);
                    }
                    attempt += 1;
                    if attempt == 1 {
                        // Retry the same plan once: a failed resize may have freed partial
                        // allocations that now coalesce into a usable block.
                        eprintln!(
                            "raptor: grow to {new_cap} tokens did not fit VRAM (attempt {attempt}); retrying same expert budget {} MiB",
                            budget >> 20
                        );
                    } else if attempt == 2 && !saved_cache_off {
                        self.gs.pi.cache_off = true;
                        budget = budget.min(total_experts.saturating_sub(256 << 20));
                        eprintln!("raptor: grow to {new_cap} tokens did not fit VRAM (attempt {attempt}); retrying partial-resident with expert budget {} MiB (cache_off={})", budget >> 20, self.gs.pi.cache_off);
                    } else {
                        budget = budget.saturating_sub(256 << 20);
                        eprintln!("raptor: grow to {new_cap} tokens did not fit VRAM (attempt {attempt}); retrying with expert budget {} MiB (cache_off={})", budget >> 20, self.gs.pi.cache_off);
                    }
                }
            }
        };
        self.gs.pi.cache_off = saved_cache_off;
        result?;
        self.cap = new_cap;
        self.log_capacity(old_cap, t0);
        Ok(())
    }

    fn resize_buffers(&mut self, new_cap: usize) -> Result<(), EngineError> {
        let ctx = Arc::clone(&self.ctx);
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        let kpool = kpool.max(1);
        let page_bytes = raptor_vk::kv_page_words(n_kv, hd) as u64 * 4;
        let new_pages = (new_cap.div_ceil(16) + 1) as u64;
        let raw_bytes = ((new_cap + self.pb_pad) * idx_dim * 4) as u64;
        let pooled_bytes = ((new_cap / kpool + 8) * idx_dim * 4) as u64;
        let gtt = self.seq_gtt;
        let regrow_mixer = |m: &mut GMixer| -> Result<(), EngineError> {
            if let GMixer::Full { kv, idx, .. } = m {
                regrow_in(&ctx, kv, new_pages * page_bytes, false, gtt)?;
                if let Some(ix) = idx {
                    regrow_in(&ctx, &mut ix.raw, raw_bytes, true, gtt || crate::qwen4_exec::qwen4_raw_in_gtt())?;
                    regrow_in(&ctx, &mut ix.pooled, pooled_bytes, true, gtt)?;
                }
            }
            Ok(())
        };
        for l in &mut self.layers {
            regrow_mixer(&mut l.mixer)?;
        }
        regrow_in(&ctx, &mut self.b.pos3_all, ((new_cap + self.pb_pad) * 12) as u64, true, gtt)?;
        let scratch = self.slots.iter().flatten().map(|s| s.cap).fold(new_cap, usize::max);
        self.fit_scratch(scratch)
    }

    /// Exchanges the working sequence's state with `s` (buffer handles only).
    fn swap_seq(&mut self, s: &mut SeqSet) {
        use std::mem::swap;
        let (mut fi, mut li) = (0, 0);
        for l in &mut self.layers {
            match &mut l.mixer {
                GMixer::Full { kv, idx, .. } => {
                    let f = &mut s.full[fi];
                    fi += 1;
                    swap(kv, &mut f.0);
                    if let (Some(ix), Some((raw, pooled))) = (idx.as_mut(), f.1.as_mut()) {
                        swap(&mut ix.raw, raw);
                        swap(&mut ix.pooled, pooled);
                    }
                }
                GMixer::Linear { conv_state, ssm_state, .. } => {
                    let x = &mut s.lin[li];
                    li += 1;
                    swap(conv_state, &mut x.0);
                    swap(ssm_state, &mut x.1);
                }
            }
        }
        swap(&mut self.b.pos3_all, &mut s.pos3_all);
        swap(&mut self.b.ple_hist, &mut s.ple_hist);
        swap(&mut self.cap, &mut s.cap);
        swap(&mut self.seq_gtt, &mut s.gtt);
        self.cpu.swap_state(&mut s.cpu);
        // The MTP drafter's own caches travel with the sequence: each slot has its own drafter state.
        if let (Some(m), Some(ms)) = (&mut self.mtp, &mut s.mtp) {
            if let GMixer::Full { kv, idx, .. } = &mut m.layer.mixer {
                swap(kv, &mut ms.kv);
                if let (Some(ix), Some(raw), Some(pooled)) = (idx.as_mut(), ms.raw.as_mut(), ms.pooled.as_mut()) {
                    swap(&mut ix.raw, raw);
                    swap(&mut ix.pooled, pooled);
                }
            }
            swap(&mut m.cap, &mut ms.cap);
        }
        swap(&mut self.pending_mtp_warm, &mut s.pending_warm);
    }

    /// Copies the working sequence's state into `set` (`to_set`) or back, each buffer up to the smaller of the two sizes:
    /// every cache is indexed by position, so a set sized for fewer tokens holds their prefix.
    fn copy_seq(&self, set: &SeqSet, to_set: bool) -> Result<(), EngineError> {
        let mut rec = self.ctx.try_begin().map_err(be)?;
        let mut cp = |work: &Buffer, other: &Buffer| {
            let n = work.size().min(other.size());
            if to_set {
                rec.copy_buf_region(work, 0, other, 0, n);
            } else {
                rec.copy_buf_region(other, 0, work, 0, n);
            }
        };
        let (mut fi, mut li) = (0, 0);
        for l in &self.layers {
            match &l.mixer {
                GMixer::Full { kv, idx, .. } => {
                    let f = &set.full[fi];
                    fi += 1;
                    cp(kv, &f.0);
                    if let (Some(ix), Some((raw, pooled))) = (idx.as_ref(), f.1.as_ref()) {
                        cp(&ix.raw, raw);
                        cp(&ix.pooled, pooled);
                    }
                }
                GMixer::Linear { conv_state, ssm_state, .. } => {
                    let x = &set.lin[li];
                    li += 1;
                    cp(conv_state, &x.0);
                    cp(ssm_state, &x.1);
                }
            }
        }
        cp(&self.b.pos3_all, &set.pos3_all);
        cp(&self.b.ple_hist, &set.ple_hist);
        rec.finish_and_wait().map_err(be)
    }

    /// A fresh (zeroed) sequence state for `cap` tokens, in VRAM or else in GTT.
    fn new_seq(&self, cap: usize) -> Result<SeqSet, EngineError> {
        let draft = self.mtp.as_ref().filter(|_| crate::engine::slot_mtp_enabled()).and_then(|m| {
            let GMixer::Full { kv, idx, .. } = &m.layer.mixer else {
                return None;
            };
            Some(DraftLayout {
                cap: m.cap,
                kv: kv.size(),
                index: idx.as_ref().map(|i| (i.raw.size(), i.pooled.size())),
                raw_gtt: crate::qwen4_exec::qwen4_raw_in_gtt(),
            })
        });
        let bytes = self.seq_vram_bytes(cap).saturating_add(draft.map_or(0, DraftLayout::vram));
        if std::env::var("RAPTOR_QWEN4_SLOT_GTT").is_ok_and(|v| v == "1") || !vram_fits(&self.ctx, bytes) {
            return self.new_seq_in(cap, true, draft);
        }
        self.new_seq_in(cap, false, draft).or_else(|_| self.new_seq_in(cap, true, draft))
    }

    /// VRAM one sequence's caches take at `cap` tokens when they are not in GTT.
    fn seq_vram_bytes(&self, cap: usize) -> u64 {
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        let kpool = kpool.max(1);
        let page_bytes = raptor_vk::kv_page_words(n_kv, hd) as u64 * 4;
        let raw_gtt = crate::qwen4_exec::qwen4_raw_in_gtt();
        let mut bytes = ((cap + self.pb_pad) * 12) as u64 + self.b.ple_hist.size();
        for l in &self.layers {
            bytes += match &l.mixer {
                GMixer::Full { idx, .. } => {
                    let kv = (cap.div_ceil(16) + 1) as u64 * page_bytes;
                    let ix = match idx {
                        Some(_) => {
                            let raw = if raw_gtt { 0 } else { (cap + self.pb_pad) * idx_dim * 4 };
                            (raw + (cap / kpool + 8) * idx_dim * 4) as u64
                        }
                        None => 0,
                    };
                    kv + ix
                }
                GMixer::Linear { conv_state, ssm_state, .. } => conv_state.size() + ssm_state.size(),
            };
        }
        bytes
    }

    fn new_seq_in(&self, cap: usize, gtt: bool, draft: Option<DraftLayout>) -> Result<SeqSet, EngineError> {
        let ctx = &self.ctx;
        let z = |n: usize| if gtt { zeros_gtt(ctx, n) } else { zeros(ctx, n) };
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        let kpool = kpool.max(1);
        let page_bytes = raptor_vk::kv_page_words(n_kv, hd) as u64 * 4;
        let kv_bytes = (cap.div_ceil(16) + 1) as u64 * page_bytes;
        let mut full = Vec::new();
        let mut lin = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                GMixer::Full { idx, .. } => {
                    let kv = if gtt {
                        ctx.create_gtt_buffer(kv_bytes)
                    } else {
                        ctx.create_device_buffer(kv_bytes)
                    }
                    .map_err(be)?;
                    let ix = match idx {
                        Some(_) => {
                            let raw = if gtt || crate::qwen4_exec::qwen4_raw_in_gtt() {
                                zeros_gtt(ctx, (cap + self.pb_pad) * idx_dim)?
                            } else {
                                zeros(ctx, (cap + self.pb_pad) * idx_dim)?
                            };
                            Some((raw, z((cap / kpool + 8) * idx_dim)?))
                        }
                        None => None,
                    };
                    full.push((kv, ix));
                }
                GMixer::Linear { conv_state, ssm_state, .. } => {
                    lin.push((z(conv_state.size() as usize / 4)?, z(ssm_state.size() as usize / 4)?));
                }
            }
        }
        // Parked snapshots never carry draft buffers: resumed requests warm a new drafter.
        let mtp = if let Some(plan) = draft {
            let kv = if gtt {
                ctx.create_gtt_buffer(plan.kv)
            } else {
                ctx.create_device_buffer(plan.kv)
            }
            .map_err(be)?;
            let (raw, pooled) = if let Some((r, p)) = plan.index {
                let raw = if gtt || plan.raw_gtt {
                    zeros_gtt(ctx, r as usize / 4)?
                } else {
                    zeros(ctx, r as usize / 4)?
                };
                (Some(raw), Some(z(p as usize / 4)?))
            } else {
                (None, None)
            };
            Some(MtpSlot {
                kv,
                raw,
                pooled,
                cap: plan.cap,
            })
        } else {
            None
        };
        Ok(SeqSet {
            cap,
            gtt,
            full,
            lin,
            pos3_all: z((cap + self.pb_pad) * 3)?,
            ple_hist: z(self.b.ple_hist.size() as usize / 4)?,
            cpu: Default::default(),
            mtp,
            pending_warm: Vec::new(),
        })
    }

    /// Host memory of a parked sequence with room for `cap` tokens (the buffers of `new_seq_in`).
    fn parked_seq_bytes(&self, cap: usize) -> u64 {
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        let kv = (cap.div_ceil(16) + 1) * raptor_vk::kv_page_words(n_kv, hd) * 4;
        let index = (cap + self.pb_pad + cap / kpool.max(1) + 8) * idx_dim * 4;
        let layers: u64 = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                GMixer::Full { idx, .. } => (kv + if idx.is_some() { index } else { 0 }) as u64,
                GMixer::Linear { conv_state, ssm_state, .. } => conv_state.size() + ssm_state.size(),
            })
            .sum();
        layers + ((cap + self.pb_pad) * 12) as u64 + self.b.ple_hist.size()
    }

    /// Makes room for `need` tokens in slot `id`'s caches (grown in place through the working set).
    fn ensure_slot_cap(&mut self, id: usize, need: usize) -> Result<(), EngineError> {
        let Some(mut set) = self.slots.get_mut(id).and_then(Option::take) else {
            return Err(EngineError::Backend(format!("qwen4exp slot {id} not allocated")));
        };
        let r = if need > set.cap && set.cap < self.max_ctx {
            self.swap_seq(&mut set);
            let want = self.tier_for(need);
            let r = self.grow(want);
            self.swap_seq(&mut set);
            r
        } else {
            Ok(())
        };
        self.slots[id] = Some(set);
        r?;
        let m = self.slots.iter().flatten().map(|s| s.cap).fold(self.cap, usize::max);
        if m > self.scratch_cap {
            self.fit_scratch(m)?;
        }
        Ok(())
    }

    fn ensure_row_scratch(&mut self) -> Result<(), EngineError> {
        if self.row_scratch.len() >= MAX_ROWS && self.row_logits_buf.is_some() {
            return Ok(());
        }
        let ctx = &self.ctx;
        let z = |n: usize| zeros(ctx, n);
        let (n, streams, n_head, _, hd, _) = self.cpu.dims();
        let (kh, vh, sd, _) = self.cpu.ssm_dims();
        let (ih, idim, itop, kpool) = self.cpu.idx_params();
        let conv_ch = 2 * kh * sd + vh * sd;
        let ch = n * streams;
        let hl = ((self.ple_conv.0 - 1) * self.ple_conv.1) as usize;
        let mut v = Vec::with_capacity(MAX_ROWS);
        for _ in 0..MAX_ROWS {
            v.push(RowScratch {
                qkv_raw: z(conv_ch)?,
                alpha: z(vh)?,
                beta: z(vh)?,
                qkv_conv: z(conv_ch)?,
                dn_out: z(vh * sd)?,
                q: z(n_head * hd)?,
                attn: z(n_head * hd)?,
                idx_q: z(ih.max(1) * idim.max(1))?,
                idx_ids: z((itop / kpool.max(1)).max(1))?,
                idx_cnt: z(1)?,
                ple_nrm: z(ch)?,
                ple_g: z(ch)?,
                ple_res: z(ch)?,
                ple_tmp: z(hl.max(1) * ch)?,
            });
        }
        let lb = ctx.create_device_buffer((MAX_ROWS * self.n_vocab * 4) as u64).map_err(be)?;
        self.row_scratch = v;
        self.row_logits_buf = Some(lb);
        Ok(())
    }

    /// Sizes the capacity-dependent scratch (`idx_score`, the identity page table) for `cap` tokens.
    fn fit_scratch(&mut self, cap: usize) -> Result<(), EngineError> {
        if cap == self.scratch_cap {
            return Ok(());
        }
        let ctx = Arc::clone(&self.ctx);
        let kpool = self.cpu.idx_params().3.max(1);
        let pages = (cap.div_ceil(16) + 1) as u64;
        let score = zeros(&ctx, (raptor_vk::idx_score_slice() as usize).min(self.pb) * (cap / kpool + 8))?;
        let pt: Vec<u32> = (0..pages as u32).collect();
        let pt_buf = ctx.create_device_buffer((pages * 4).max(16)).map_err(be)?;
        ctx.upload(&pt_buf, 0, bytemuck::cast_slice(&pt)).map_err(be)?;
        self.b.idx_score = score;
        self.b.pt = pt_buf;
        self.scratch_cap = cap;
        Ok(())
    }

    fn log_capacity(&self, old_cap: usize, t0: std::time::Instant) {
        let new_cap = self.cap;
        let (mut nres, mut nhost, mut ncpu) = (0, 0, 0);
        for p in &self.gs.place {
            match p {
                Place::Resident => nres += 1,
                Place::Host(_) => nhost += 1,
                Place::Cpu => ncpu += 1,
            }
        }
        eprintln!(
            "raptor: qwen4exp context capacity {old_cap} -> {new_cap} tokens in {:.0} ms (experts: {nres} resident, {nhost} host, {ncpu} CPU)",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }

    fn replan_gain(&self, budget: u64) -> u64 {
        let target = self.gs.pi.plan(budget).0;
        // A slot granted elsewhere is not free space for context growth.
        let held = |plan: &[Place]| plan.iter().enumerate().map(|(il, &p)| self.held_vram(p, il)).sum::<u64>();
        held(&self.gs.place).saturating_sub(held(&target))
    }

    /// Moves the expert placement exactly onto the plan for `budget` bytes of VRAM, the one a fresh load with that context
    /// would choose. Experts are not state (their weights are the mmap'd GGUF), so layers may move in either direction;
    /// everything that changes is released before anything is allocated.
    fn replan(&mut self, budget: u64) -> Result<(), EngineError> {
        self.staged_layers = [None; 2];
        let (target, _) = self.gs.pi.plan(budget);
        let ctx = Arc::clone(&self.ctx);
        let g = Arc::clone(&self.gguf);
        let n_exp_total = self.cpu.n_expert_used().0;
        let (lw, _, _) = self.cpu.weights();
        let before = self.gs.place.clone();
        // Release first, then allocate: what a layer gives up pays for what another takes. A layer whose build fails
        // stays on the CPU, which is always valid.
        for il in 0..target.len() {
            let (cur, eff) = (before[il], target[il]);
            if cur == eff {
                continue;
            }
            if matches!((cur, eff), (Place::Host(_), Place::Host(_))) {
                if let Some(e) = self.layers[il].exp.as_mut() {
                    e.cache = None;
                }
            } else {
                self.layers[il].exp = None;
                self.gs.place[il] = Place::Cpu;
            }
        }
        for il in 0..target.len() {
            let (cur, eff) = (before[il], target[il]);
            if cur == eff {
                continue;
            }
            let f = &lw[il].ffn;
            if matches!((cur, eff), (Place::Host(_), Place::Host(_))) {
                if let (Some(e), Place::Host(b)) = (self.layers[il].exp.as_mut(), eff) {
                    if b > 0 {
                        e.cache = crate::expert_cache::ExpertCache::new(&ctx, &[e.g_slice, e.u_slice, e.d_slice], n_exp_total, b);
                    }
                }
            } else if eff != Place::Cpu {
                self.layers[il].exp = build_exp(&ctx, &g, [&f.gate_exps, &f.up_exps, &f.down_exps], eff, n_exp_total)?;
            }
            self.gs.place[il] = eff;
        }
        // The staging buffers hold one host layer; a resident layer that moved to host memory may be larger.
        let mut need = [0u64; 3];
        for (il, l) in self.layers.iter().enumerate() {
            if !self.direct_host && l.exp.as_ref().is_some_and(|e| e.in_gtt) {
                let f = &lw[il].ffn;
                for (m, t) in need.iter_mut().zip([&f.gate_exps, &f.up_exps, &f.down_exps]) {
                    *m = (*m).max(t.info.n_bytes);
                }
            }
        }
        let fits = need.iter().all(|&n| n == 0)
            || self
                .stage
                .as_ref()
                .is_some_and(|s| s.iter().zip(need).all(|(b, n)| b.size() >= n.max(16)));
        if !fits {
            self.stage = None;
            let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
            self.stage = Some([mk(need[0])?, mk(need[1])?, mk(need[2])?]);
        }
        // The second set follows the first (dropped while no layer is host-resident or some run on the CPU).
        let want2 = self.gs.room2 && need.iter().any(|&n| n > 0) && self.layers.iter().all(|l| l.exp.is_some());
        let fits2 = self
            .stage2
            .as_ref()
            .is_some_and(|s| s.iter().zip(need).all(|(b, n)| b.size() >= n.max(16)));
        if !want2 {
            self.stage2 = None;
        } else if !fits2 {
            self.stage2 = None;
            let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
            self.stage2 = Some([mk(need[0])?, mk(need[1])?, mk(need[2])?]);
        }
        Ok(())
    }

    /// Uploads the MTP head from `mg` (see `Qwen4Exec::load_mtp`); its experts go to host-visible memory.
    fn attach_mtp(&mut self, mg: &Arc<GgufFile>, slots: usize) -> Result<(), EngineError> {
        let w = self
            .cpu
            .load_mtp(mg)
            .ok_or_else(|| EngineError::Unsupported("not a matching Qwen4 MTP file".into()))?;
        let ctx = Arc::clone(&self.ctx);
        let (n, hc, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, idx_kpool) = self.cpu.idx_params();
        let before = ctx.device_buffer_bytes();
        let mtp_cap = MTP_CAP0.min(self.max_ctx.max(256));
        let n_pages = mtp_cap.div_ceil(16) + 1;
        let page_words = raptor_vk::kv_page_words(n_kv, hd);
        let l = &w.layer;
        let Mixer::Full {
            q,
            k,
            v,
            q_norm,
            k_norm,
            o,
            idx,
        } = &l.mixer
        else {
            return Err(EngineError::Unsupported("MTP block is not a full-attention layer".into()));
        };
        let mixer = GMixer::Full {
            q: upload_mat(&ctx, mg, q)?,
            k: upload_mat(&ctx, mg, k)?,
            v: upload_mat(&ctx, mg, v)?,
            o: upload_mat(&ctx, mg, o)?,
            q_norm: upload_f32(&ctx, q_norm)?,
            k_norm: upload_f32(&ctx, k_norm)?,
            kv: ctx.create_device_buffer(((n_pages * page_words) as u64 * 4).max(16)).map_err(be)?,
            idx: match idx {
                Some(w) => Some(GIdx {
                    q_proj: upload_mat(&ctx, mg, &w.q_proj)?,
                    k_proj: upload_mat(&ctx, mg, &w.k_proj)?,
                    q_norm: upload_f32(&ctx, &w.q_norm)?,
                    k_norm: upload_f32(&ctx, &w.k_norm)?,
                    raw: zeros_idx_raw(&ctx, (mtp_cap + self.pb_pad) * idx_dim)?,
                    pooled: zeros(&ctx, (mtp_cap / idx_kpool.max(1) + 8) * idx_dim)?,
                }),
                None => None,
            },
        };
        // The MTP block runs one token at a time, so its experts never take the grouped path that copies a layer
        // into the staging buffers: their size does not matter here.
        let f = &l.ffn;
        let gate = upload_experts(&ctx, mg, &f.gate_exps, true)?;
        let up = upload_experts(&ctx, mg, &f.up_exps, true)?;
        let down = upload_experts(&ctx, mg, &f.down_exps, true)?;
        let (g_slice, u_slice, d_slice) = (
            gate.m as u64 * gate.row_bytes,
            up.m as u64 * up.row_bytes,
            down.m as u64 * down.row_bytes,
        );
        let n_exp_total = f.router.info.ne[1] as usize;
        let cache = if slots > 0 {
            crate::expert_cache::ExpertCache::new(&ctx, &[g_slice, u_slice, d_slice], n_exp_total, slots)
        } else {
            None
        };
        let sg = GMat {
            buf: upload_f32(&ctx, &f.gate_sh_inp)?,
            ty: WType::F32,
            k: f.gate_sh_inp.len() as u32,
            m: 1,
            row_bytes: f.gate_sh_inp.len() as u64 * 4,
        };
        let layer = GLayer {
            ple: None,
            exp: Some(GExp {
                g_slice,
                u_slice,
                d_slice,
                gate,
                up,
                down,
                in_gtt: true,
                cache,
            }),
            hc_attn: upload_hc(&ctx, mg, &l.hc_attn)?,
            hc_ffn: upload_hc(&ctx, mg, &l.hc_ffn)?,
            mixer,
            router: upload_mat(&ctx, mg, &f.router)?,
            gate_sh: upload_mat(&ctx, mg, &f.gate_sh)?,
            up_sh: upload_mat(&ctx, mg, &f.up_sh)?,
            down_sh: upload_mat(&ctx, mg, &f.down_sh)?,
            sg,
        };
        self.mtp = Some(GMtp {
            layer,
            cap: mtp_cap,
            eh: upload_mat(&ctx, mg, &w.eh_proj)?,
            enorm: upload_f32(&ctx, &w.enorm)?,
            hnorm: upload_f32(&ctx, &w.hnorm)?,
            head: upload_hc(&ctx, mg, &w.head)?,
            in4: zeros(&ctx, hc * 2 * n)?,
            emb: zeros(&ctx, n)?,
            hrows: zeros(&ctx, MTP_WARM_ROWS * hc * n)?,
            erows: zeros(&ctx, MTP_WARM_ROWS * n)?,
            amax: zeros(&ctx, 4)?,
            device_bytes_at_load: ctx.device_buffer_bytes().saturating_sub(before),
        });
        Ok(())
    }

    /// Records one MTP block pass for the pair (residual `b.res`, embedding `emb`) at drafter slot `pos`; the block's
    /// output residual is left in `b.res` (the next chained draft's `h`).
    fn rec_mtp_block(&self, rec: &mut raptor_vk::Recorder<'_>, m: &GMtp, emb: (&Buffer, u64), pos: usize) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        let l = &m.layer;
        // Compute enorm(e) once and copy to the other streams, in parallel with per-stream hnorm(h_s).
        rec.rms_norm_batch_io(emb.0, emb.1, nn, &m.enorm, 0, &m.in4, 0, nn, nn, eps, 1);
        for s in 0..streams {
            let o = (s * n) as u64;
            rec.rms_norm_batch_io(
                &b.res,
                o,
                nn,
                &m.hnorm,
                o,
                &m.in4,
                s as u64 * 2 * n as u64 + n as u64,
                nn,
                nn,
                eps,
                1,
            );
        }
        rec.barrier();
        for s in 1..streams {
            rec.copy(&m.in4, 0, &m.in4, s as u64 * 2 * n as u64, nn);
        }
        rec.barrier();
        Self::mm(rec, &m.eh, 0, m.eh.m, &m.in4, &b.res, st);
        rec.barrier();
        let rope0 = (pos as i64 + self.delta) as u32;
        self.rec_hc_mix(rec, &l.hc_attn, &b.inj_a, 1);
        self.rec_full(rec, l, pos, 1, rope0, false, &self.attention_plan(pos, 1));
        rec.hc_combine_batch(&b.res, &b.block, &b.inj_a, nn, st, 1);
        rec.barrier();
        self.rec_hc_mix(rec, &l.hc_ffn, &b.inj_f, 1);
        self.rec_ffn_in(rec, l, 1);
        let e = l.exp.as_ref().unwrap();
        self.rec_routed(rec, e, 1, 40, Some(l), None, graph::draft_pass(e, self.cpu.n_expert_used().1));
        rec.hc_combine_add_batch(&b.res, &b.sh_out, &b.moe_up, &b.inj_f, nn, st, 1);
        rec.barrier();
    }

    /// Records only the KV and indexer cache writes of the MTP block for `bt` pairs (`h_in`, `e_in`) starting at
    /// drafter slot `pos0`. Skips Q projection, attention, output projection, and the FFN/MoE block, none of which
    /// affect persistent state when warming the drafter's KV cache.
    fn rec_mtp_kv_only(
        &self,
        rec: &mut raptor_vk::Recorder<'_>,
        m: &GMtp,
        h_in: (&Buffer, u64),
        e_in: (&Buffer, u64),
        pos0: usize,
        bt: u32,
    ) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        let l = &m.layer;
        let in_buf = if bt == 1 { &m.in4 } else { &b.e_tmp };
        let h_stride = st * nn;
        let in_stride = st * 2 * nn;
        if bt == 1 {
            rec.rms_norm_batch_io(e_in.0, e_in.1, nn, &m.enorm, 0, in_buf, 0, nn, nn, eps, 1);
            for s in 0..streams {
                let o = (s * n) as u64;
                rec.rms_norm_batch_io(
                    h_in.0,
                    h_in.1 + o,
                    h_stride,
                    &m.hnorm,
                    o,
                    in_buf,
                    s as u64 * 2 * n as u64 + n as u64,
                    in_stride,
                    nn,
                    eps,
                    1,
                );
            }
            rec.barrier();
            for s in 1..streams {
                rec.copy(in_buf, 0, in_buf, s as u64 * 2 * n as u64, nn);
            }
            rec.barrier();
        } else {
            for s in 0..streams {
                let o = (s * n) as u64;
                rec.rms_norm_batch_io(
                    e_in.0,
                    e_in.1,
                    nn,
                    &m.enorm,
                    0,
                    in_buf,
                    s as u64 * 2 * n as u64,
                    in_stride,
                    nn,
                    eps,
                    bt,
                );
                rec.rms_norm_batch_io(
                    h_in.0,
                    h_in.1 + o,
                    h_stride,
                    &m.hnorm,
                    o,
                    in_buf,
                    s as u64 * 2 * n as u64 + n as u64,
                    in_stride,
                    nn,
                    eps,
                    bt,
                );
            }
            rec.barrier();
        }
        Self::mm(rec, &m.eh, 0, m.eh.m, in_buf, &b.res, bt * st);
        rec.barrier();
        let rope0 = (pos0 as i64 + self.delta) as u32;
        self.rec_hc_mix(rec, &l.hc_attn, &b.inj_a, bt);
        self.rec_full_kv_only(rec, l, pos0, bt, rope0);
    }

    /// Ensures the MTP drafter's own KV/indexer buffers can hold `need` tokens (independent of main `self.cap`).
    fn ensure_mtp_cap(&mut self, need: usize) -> Result<(), EngineError> {
        let Some(cur_cap) = self.mtp.as_ref().map(|m| m.cap) else {
            return Ok(());
        };
        if need <= cur_cap {
            return Ok(());
        }
        let mut new_cap = cur_cap.max(256);
        while new_cap < need {
            new_cap = new_cap.saturating_mul(2);
        }
        let new_cap = new_cap.min(self.max_ctx.max(need));
        if new_cap > self.cap {
            self.ensure_cap(new_cap)?;
        }
        let ctx = Arc::clone(&self.ctx);
        let (_, _, _, n_kv, hd, _) = self.cpu.dims();
        let (_, idx_dim, _, kpool) = self.cpu.idx_params();
        let kpool = kpool.max(1);
        let page_bytes = raptor_vk::kv_page_words(n_kv, hd) as u64 * 4;
        let new_pages = (new_cap.div_ceil(16) + 1) as u64;
        let raw_bytes = ((new_cap + self.pb_pad) * idx_dim * 4) as u64;
        let pooled_bytes = ((new_cap / kpool + 8) * idx_dim * 4) as u64;
        if let Some(m) = &mut self.mtp {
            if let GMixer::Full { kv, idx, .. } = &mut m.layer.mixer {
                regrow(&ctx, kv, new_pages * page_bytes, false)?;
                if let Some(ix) = idx {
                    regrow_in(&ctx, &mut ix.raw, raw_bytes, true, crate::qwen4_exec::qwen4_raw_in_gtt())?;
                    regrow(&ctx, &mut ix.pooled, pooled_bytes, true)?;
                }
            }
            m.cap = new_cap;
        }
        Ok(())
    }

    /// One MTP draft: greedy next-token prediction for the pair (`h`, `token`) at drafter slot `pos`. `h` is the main
    /// model's 4-stream residual, or None to chain from the previous draft's output. Any deferred 1-row gap-fill warms
    /// from `mtp_warm_rows` are folded into this submit (KV/indexer only) so they pay no extra fence wait or FFN work.
    fn mtp_draft_step(&mut self, h: Option<&[f32]>, token: u32, pos: usize) -> Result<u32, EngineError> {
        let max_pos = self.pending_mtp_warm.iter().map(|w| w.2).fold(pos, usize::max);
        self.ensure_mtp_cap(max_pos + 8)?;
        let ctx = Arc::clone(&self.ctx);
        let pending = std::mem::take(&mut self.pending_mtp_warm);
        let pending_embs: Vec<Vec<f32>> = pending.iter().map(|w| self.cpu.embed_row(w.1)).collect();
        let emb = self.cpu.embed_row(token);
        let m = self.mtp.as_ref().ok_or_else(|| EngineError::Unsupported("no MTP head".into()))?;
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(defer_barriers());
        for ((wh, _, wpos), wemb) in pending.iter().zip(&pending_embs) {
            rec.update(&self.b.res, 0, bytemuck::cast_slice(wh));
            rec.update(&m.emb, 0, bytemuck::cast_slice(wemb));
            rec.barrier();
            self.rec_mtp_kv_only(&mut rec, m, (&self.b.res, 0), (&m.emb, 0), *wpos, 1);
        }
        rec.update(&m.emb, 0, bytemuck::cast_slice(&emb));
        if let Some(h) = h {
            rec.update(&self.b.res, 0, bytemuck::cast_slice(h));
        }
        rec.barrier();
        self.rec_mtp_block(&mut rec, m, (&m.emb, 0), pos);
        self.rec_hc_mix(&mut rec, &m.head, &self.b.inj_a, 1);
        let o = &self.output;
        rec.qmv(o.ty, &o.buf, 0, &self.b.mixed, 0, &self.b.logits, 0, o.k, o.m);
        rec.barrier();
        rec.argmax(&self.b.logits, 0, &m.amax, self.n_vocab as u32);
        rec.barrier();
        let mut out = [0u32; 1];
        rec.finish_and_read(&mut [(&m.amax, 0, bytemuck::cast_slice_mut(&mut out))])
            .map_err(be)?;
        Ok(out[0])
    }

    /// Feeds pairs (`hs[i]`, `tokens[i]`) to the drafter at slots `pos0 + i` (KV only, no prediction), one submit.
    /// Single-row gap-fills during decode are deferred and folded into the next `mtp_draft_step` submit.
    fn mtp_warm_rows(&mut self, hs: &[Vec<f32>], tokens: &[u32], pos0: usize) -> Result<usize, EngineError> {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let hw = n * streams;
        let cnt = hs.len().min(tokens.len()).min(MTP_WARM_ROWS);
        if cnt == 0 {
            return Ok(0);
        }
        if self.mtp.is_none() {
            return Err(EngineError::Unsupported("no MTP head".into()));
        }
        if cnt == 1 && self.pending_mtp_warm.len() < 4 {
            if hs[0].len() != hw {
                return Ok(0);
            }
            self.ensure_mtp_cap(pos0 + 8)?;
            self.pending_mtp_warm.push((hs[0].clone(), tokens[0], pos0));
            return Ok(1);
        }
        self.pending_mtp_warm.clear();
        self.ensure_mtp_cap(pos0 + MTP_WARM_ROWS + 8)?;
        let ctx = Arc::clone(&self.ctx);
        let m = self.mtp.as_ref().ok_or_else(|| EngineError::Unsupported("no MTP head".into()))?;
        let mut h_all = Vec::with_capacity(cnt * hw);
        let mut e_all = Vec::with_capacity(cnt * n);
        for i in 0..cnt {
            if hs[i].len() != hw {
                return Ok(0);
            }
            h_all.extend_from_slice(&hs[i]);
            e_all.extend(self.cpu.embed_row(tokens[i]));
        }
        ctx.upload(&m.hrows, 0, bytemuck::cast_slice(&h_all)).map_err(be)?;
        ctx.upload(&m.erows, 0, bytemuck::cast_slice(&e_all)).map_err(be)?;
        let t0 = std::time::Instant::now();
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(defer_barriers());
        let max_bt = ((self.b.e_tmp.size() as usize / 4) / (streams * 2 * n)).max(1);
        let mut off = 0usize;
        while off < cnt {
            let bt = (cnt - off).min(max_bt);
            self.rec_mtp_kv_only(
                &mut rec,
                m,
                (&m.hrows, (off * hw) as u64),
                (&m.erows, (off * n) as u64),
                pos0 + off,
                bt as u32,
            );
            off += bt;
        }
        rec.finish_and_wait().map_err(be)?;
        if std::env::var_os("RAPTOR_QWEN4_PROF").is_some() {
            eprintln!("raptor: mtp warm {cnt} rows in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(cnt)
    }

    /// Allocates the speculative-verify state (rollback snapshots, per-row logits) for up to `cap` drafted tokens.
    fn ensure_ver(&mut self, cap: usize) -> Result<(), EngineError> {
        if self.ver.as_ref().is_some_and(|v| v.cap >= cap) {
            return Ok(());
        }
        self.ver = None;
        let ctx = &self.ctx;
        let mk = |bytes: u64| ctx.create_device_buffer(bytes.max(16)).map_err(be);
        let mut snaps = Vec::new();
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                snaps.push((mk(conv_state.size() * cap as u64)?, mk(ssm_state.size() * cap as u64)?));
            }
        }
        let rows = (cap + 1).max(self.block_rows) as u64;
        self.ver = Some(Ver {
            snaps,
            ple_snap: mk(self.b.ple_hist.size())?,
            vlogits: mk(rows * self.n_vocab as u64 * 4)?,
            vargmax: mk(rows * 4)?,
            cap,
        });
        Ok(())
    }

    /// Normal MTP uses per-row snapshots. Wider greedy blocks use one pre-block checkpoint.
    fn verify(&mut self, tokens: &[u32], pos0: usize, logits: bool) -> Result<bool, EngineError> {
        check_request_control(self.request_control.as_ref(), false)?;
        let mode = graph::verify(tokens.len(), self.ver_cap, self.block_rows, logits);
        if mode == 0 || self.ensure_ver(self.ver_cap).is_err() {
            return Ok(false);
        }
        self.replay_block = (mode == 2).then(|| (pos0, tokens.to_vec()));
        let inputs: Vec<Inp> = tokens
            .iter()
            .enumerate()
            .map(|(i, &t)| Inp {
                emb: self.cpu.embed_row(t),
                hist_tok: t,
                rope: [(pos0 as i64 + i as i64 + self.delta) as i32; 3],
            })
            .collect();
        self.vbt = tokens.len();
        self.vlogits_out = logits;
        let r = self.run_inputs(&inputs, pos0, true, None);
        self.vbt = 0;
        if r.is_err() {
            self.replay_block = None;
        }
        r.map(|_| true)
    }

    fn verify_rows(&self) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let hw = self.vout.2.len() / self.vout.1.len().max(1);
        (
            self.vout.0.chunks(self.n_vocab).map(<[f32]>::to_vec).collect(),
            self.vout.2.chunks(hw.max(1)).map(<[f32]>::to_vec).collect(),
        )
    }

    /// Matmul of `bt` token rows: matvec for a single token (bit-identical to the decode path), tiled matmul otherwise.
    #[allow(clippy::too_many_arguments)]
    fn mm(rec: &mut raptor_vk::Recorder<'_>, m: &GMat, w_off: u64, rows: u32, x: &Buffer, y: &Buffer, bt: u32) {
        if bt == 1 {
            rec.qmv(m.ty, &m.buf, w_off, x, 0, y, 0, m.k, rows);
        } else {
            rec.qmm(m.ty, &m.buf, w_off, x, 0, y, 0, m.k, rows, bt);
        }
    }

    /// Hyper-connection mixer on the GPU for `bt` tokens: `res` -> `mixed` (and the inject values into `inj`).
    fn rec_hc_mix(&self, rec: &mut raptor_vk::Recorder<'_>, hc: &GHc, inj: &Buffer, bt: u32) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        rec.rms_norm_groups_quant_io(&b.res, 0, st * nn, &hc.norm, 0, &b.xn, 0, st * nn, nn, eps, bt, st);
        rec.barrier();
        Self::mm(rec, &hc.down, 0, hc.down.m, &b.xn, &b.li, bt);
        rec.barrier();
        let n_inj = if hc.inject { st } else { 0 };
        rec.hc_lo_batch(&b.li, &b.lo, inj, hc.down.m - n_inj, n_inj, 1.0 / streams as f32, bt);
        rec.barrier();
        Self::mm(rec, &hc.up, 0, hc.up.m, &b.lo, &b.gate, bt);
        rec.barrier();
        rec.hc_gate_mix_quant(&b.xn, &b.gate, &b.mixed, nn, st, bt);
        rec.barrier();
    }

    /// PLE layer on the GPU for `bt` tokens (their embeddings are in `b.ple_e`): updates `res` and the conv history.
    fn rec_ple(&self, rec: &mut raptor_vk::Recorder<'_>, p: &GPle, bt: u32) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let (nn, st) = (n as u32, streams as u32);
        let ch = nn * st;
        let (kern, dil) = self.ple_conv;
        let hl = (kern - 1) * dil;
        if let (Some(v), true) = (&self.ver, self.vbt >= 2) {
            rec.copy_buf_region(&b.ple_hist, 0, &v.ple_snap, 0, (hl * ch) as u64 * 4);
        }
        Self::mm(rec, &p.key, 0, p.key.m, &b.ple_e, &b.ple_key, bt);
        Self::mm(rec, &p.value, 0, p.value.m, &b.ple_e, &b.ple_val, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_key, 0, ch, &p.norm_key, 0, &b.ple_keyn, 0, ch, nn, eps, bt, st);
        rec.rms_norm_groups_io(&b.res, 0, ch, &p.norm_query, 0, &b.ple_qn, 0, ch, nn, eps, bt, st);
        rec.barrier();
        rec.ple_gate(&b.ple_keyn, &b.ple_qn, &b.ple_val, &b.ple_g, nn, st, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_g, 0, ch, &p.norm_conv, 0, &b.ple_nrm, 0, ch, nn, eps, bt, st);
        rec.barrier();
        rec.ple_conv(&b.ple_hist, &b.ple_nrm, &p.conv, &b.ple_g, &b.res, ch, kern, dil, bt);
        rec.barrier();
        // New history = last `hl` rows of [history; chunk].
        let rb = ch as u64 * 4;
        if bt >= hl {
            rec.copy_buf_region(&b.ple_nrm, (bt - hl) as u64 * rb, &b.ple_hist, 0, hl as u64 * rb);
        } else {
            let keep = (hl - bt) as u64 * rb;
            rec.copy_buf_region(&b.ple_hist, bt as u64 * rb, &b.ple_tmp, 0, keep);
            rec.copy_buf_region(&b.ple_tmp, 0, &b.ple_hist, 0, keep);
            rec.copy_buf_region(&b.ple_nrm, 0, &b.ple_hist, keep, bt as u64 * rb);
        }
        rec.barrier();
    }

    fn rec_linear(&self, rec: &mut raptor_vk::Recorder<'_>, l: &GLayer, bt: u32, snap: Option<&(Buffer, Buffer)>) {
        let GMixer::Linear {
            qkvz,
            ba,
            out,
            conv_w,
            dt_bias,
            a,
            norm,
            conv_state,
            ssm_state,
        } = &l.mixer
        else {
            unreachable!()
        };
        let (eps, _) = self.cpu.eps_base();
        let (kh, vh, sd, k_conv) = self.cpu.ssm_dims();
        let conv_ch = (2 * kh * sd + vh * sd) as u32;
        let b = &self.b;
        Self::mm(rec, qkvz, 0, conv_ch, &b.mixed, &b.qkv_raw, bt);
        Self::mm(rec, qkvz, qkvz.rows_off(conv_ch), qkvz.m - conv_ch, &b.mixed, &b.z, bt);
        Self::mm(rec, ba, 0, vh as u32, &b.mixed, &b.beta, bt);
        Self::mm(rec, ba, ba.rows_off(vh as u32), vh as u32, &b.mixed, &b.alpha, bt);
        rec.barrier();
        let n_snap = bt.saturating_sub(1);
        let snap = snap.filter(|_| (2..=9).contains(&bt));
        match snap {
            Some((cs, _)) => rec.ssm_conv_silu_batch_snap(
                &b.qkv_raw,
                conv_w,
                conv_state,
                &b.qkv_conv,
                conv_ch,
                k_conv as u32,
                bt,
                Some((cs, n_snap)),
            ),
            None => rec.ssm_conv_silu_batch(&b.qkv_raw, conv_w, conv_state, &b.qkv_conv, conv_ch, k_conv as u32, bt),
        }
        rec.barrier();
        rec.deltanet_step_batch_snap(
            &b.qkv_conv,
            &b.alpha,
            &b.beta,
            dt_bias,
            a,
            ssm_state,
            &b.dn_out,
            kh as u32,
            vh as u32,
            sd as u32,
            eps,
            bt,
            snap.map(|(_, ss)| (ss, n_snap)),
        );
        rec.barrier();
        rec.gated_rms_norm_sigmoid_batch(&b.dn_out, norm, &b.z, &b.dn_norm, vh as u32, sd as u32, eps, bt);
        rec.barrier();
        Self::mm(rec, out, 0, out.m, &b.dn_norm, &b.block, bt);
        rec.barrier();
    }

    /// Records only the KV and indexer key writes of a full-attention layer (used for MTP prompt warmup and
    /// 1-row gap-fills, where the layer's attention output and FFN are discarded).
    fn rec_full_kv_only(&self, rec: &mut raptor_vk::Recorder<'_>, l: &GLayer, pos0: usize, bt: u32, rope0: u32) {
        let GMixer::Full { k, v, k_norm, kv, idx, .. } = &l.mixer else {
            unreachable!()
        };
        let (_, _, _, n_kv, hd, n_rot) = self.cpu.dims();
        let (eps, base) = self.cpu.eps_base();
        let b = &self.b;
        let (nkv, hdu) = (n_kv as u32, hd as u32);
        let (_, idim, _, kpool) = self.cpu.idx_params();
        Self::mm(rec, k, 0, k.m, &b.mixed, &b.k, bt);
        Self::mm(rec, v, 0, v.m, &b.mixed, &b.v, bt);
        if let Some(ix) = idx {
            Self::mm(rec, &ix.k_proj, 0, ix.k_proj.m, &b.mixed, &b.idx_k, bt);
        }
        rec.barrier();
        rec.rms_norm_heads_batch(&b.k, 0, k_norm, nkv, hdu, eps, bt);
        if let Some(ix) = idx {
            rec.copy(&b.idx_k, 0, &ix.raw, (pos0 * idim) as u64, bt * idim as u32);
        }
        rec.barrier();
        if bt == 1 {
            rec.rope(&b.q, 0, &b.k, 0, 0, nkv, hdu, n_rot as u32, rope0, base, 1);
        } else {
            rec.rope_ext_batch(&b.q, 0, &b.k, 0, &b.factors, false, 0, nkv, hdu, n_rot as u32, rope0, base, 1, bt);
        }
        rec.barrier();
        if bt == 1 {
            rec.kv_write(&b.k, 0, &b.v, 0, kv, 0, &b.pt, 0, pos0 as u32, nkv * hdu, hdu);
        } else {
            rec.kv_write_batch(&b.k, 0, &b.v, 0, kv, 0, &b.pt, 0, pos0 as u32, nkv * hdu, hdu, bt);
        }
        if let Some(ix) = idx {
            let (b_lo, b_hi) = (pos0 / kpool, (pos0 + bt as usize) / kpool);
            if b_hi > b_lo {
                let secs = self.cpu.rope_sections().map(|v| v as u32);
                rec.idx_pool(
                    &ix.raw,
                    &ix.k_norm,
                    &ix.pooled,
                    &b.pos3_all,
                    b_lo as u32,
                    (b_hi - b_lo) as u32,
                    kpool as u32,
                    idim as u32,
                    n_rot as u32,
                    base,
                    eps,
                    [secs[0], secs[1], secs[2]],
                );
            }
        }
        rec.barrier();
    }

    fn attention_plan(&self, pos: usize, rows: usize) -> graph::Attention {
        let (_, _, top, pool) = self.cpu.idx_params();
        graph::attention(pos, rows, self.cap, pool, top, std::env::var("RAPTOR_QWEN4_DENSE").is_ok())
    }

    #[allow(clippy::too_many_arguments)]
    fn rec_full(
        &self,
        rec: &mut raptor_vk::Recorder<'_>,
        l: &GLayer,
        pos0: usize,
        bt: u32,
        rope0: u32,
        mrope: bool,
        plan: &graph::Attention,
    ) {
        let GMixer::Full {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            kv,
            idx,
        } = &l.mixer
        else {
            unreachable!()
        };
        let (_, _, n_head, n_kv, hd, n_rot) = self.cpu.dims();
        let (eps, base) = self.cpu.eps_base();
        let b = &self.b;
        let (nh, nkv, hdu) = (n_head as u32, n_kv as u32, hd as u32);
        Self::mm(rec, q, 0, q.m, &b.mixed, &b.q_full, bt);
        Self::mm(rec, k, 0, k.m, &b.mixed, &b.k, bt);
        Self::mm(rec, v, 0, v.m, &b.mixed, &b.v, bt);
        rec.barrier();
        rec.split_qg_batch(&b.q_full, &b.q, &b.g, nh, hdu, bt);
        rec.barrier();
        rec.rms_norm_heads_batch(&b.q, 0, q_norm, nh, hdu, eps, bt);
        rec.rms_norm_heads_batch(&b.k, 0, k_norm, nkv, hdu, eps, bt);
        rec.barrier();
        let secs = self.cpu.rope_sections().map(|v| v as u32);
        if mrope {
            rec.rope_imrope_batch(&b.q, 0, &b.k, 0, &b.rope_pos, nh, nkv, hdu, n_rot as u32, secs, base, bt);
        } else if bt == 1 {
            rec.rope(&b.q, 0, &b.k, 0, nh, nkv, hdu, n_rot as u32, rope0, base, 1);
        } else {
            rec.rope_ext_batch(&b.q, 0, &b.k, 0, &b.factors, false, nh, nkv, hdu, n_rot as u32, rope0, base, 1, bt);
        }
        rec.barrier();
        if bt == 1 {
            rec.kv_write(&b.k, 0, &b.v, 0, kv, 0, &b.pt, 0, pos0 as u32, nkv * hdu, hdu);
        } else {
            rec.kv_write_batch(&b.k, 0, &b.v, 0, kv, 0, &b.pt, 0, pos0 as u32, nkv * hdu, hdu, bt);
        }
        rec.barrier();
        // Indexer: keep the raw/pooled key caches current; past ~2050 tokens also pick the blocks to attend.
        let (ih, idim, _, kpool) = self.cpu.idx_params();
        let top_pool = plan.top_pool as u32;
        let sparse = idx.is_some() && plan.sparse;
        if let Some(ix) = idx {
            let (ihu, idu, kp) = (ih as u32, idim as u32, kpool as u32);
            Self::mm(rec, &ix.k_proj, 0, ix.k_proj.m, &b.mixed, &b.idx_k, bt);
            if sparse {
                Self::mm(rec, &ix.q_proj, 0, ix.q_proj.m, &b.mixed, &b.idx_q, bt);
            }
            rec.barrier();
            rec.copy(&b.idx_k, 0, &ix.raw, (pos0 * idim) as u64, bt * idu);
            if sparse {
                rec.rms_norm_heads_batch(&b.idx_q, 0, &ix.q_norm, ihu, idu, eps, bt);
            }
            rec.barrier();
            if sparse {
                // idx_k only serves as the (unused) key operand of the shared rope kernel here.
                if mrope {
                    rec.rope_imrope_batch(&b.idx_q, 0, &b.idx_k, 0, &b.rope_pos, ihu, 1, idu, n_rot as u32, secs, base, bt);
                } else if bt == 1 {
                    rec.rope(&b.idx_q, 0, &b.idx_k, 0, ihu, 1, idu, n_rot as u32, rope0, base, 1);
                } else {
                    rec.rope_ext_batch(
                        &b.idx_q,
                        0,
                        &b.idx_k,
                        0,
                        &b.factors,
                        false,
                        ihu,
                        1,
                        idu,
                        n_rot as u32,
                        rope0,
                        base,
                        1,
                        bt,
                    );
                }
            }
            if plan.pool_count > 0 {
                rec.idx_pool(
                    &ix.raw,
                    &ix.k_norm,
                    &ix.pooled,
                    &b.pos3_all,
                    plan.pool_first as u32,
                    plan.pool_count as u32,
                    kp,
                    idu,
                    n_rot as u32,
                    base,
                    eps,
                    [secs[0], secs[1], secs[2]],
                );
            }
            rec.barrier();
            if sparse {
                let stride = plan.stride as u32;
                let wscale = 1.0 / (idim as f32).sqrt();
                rec.idx_topk(
                    &b.idx_q,
                    &ix.pooled,
                    &b.idx_score,
                    &b.idx_ids,
                    &b.idx_cnt,
                    pos0 as u32,
                    kp,
                    top_pool,
                    ihu,
                    idu,
                    stride,
                    wscale,
                    bt,
                );
                rec.barrier();
            }
        }
        if sparse {
            let scale = 1.0 / (hd as f32).sqrt();
            rec.attn_sparse(
                &b.q,
                kv,
                0,
                &b.pt,
                &b.idx_ids,
                &b.idx_cnt,
                &b.attn,
                nh,
                nkv,
                hdu,
                pos0 as u32,
                kpool as u32,
                top_pool,
                scale,
                bt,
            );
        } else if plan.prefill {
            rec.attention_prefill(&b.q, 0, kv, 0, &b.pt, 0, &b.attn, 0, nh, nkv, hdu, pos0 as u32, 0, bt);
        } else {
            // Small batches (MTP speculative verify): per-token decode attention keeps
            // split-K parallelism instead of launching 256-row flash prefill for 2-3 queries.
            let qd = (nh * hdu) as u64;
            for t in 0..bt as u64 {
                rec.attention_swa(
                    &b.q,
                    t * qd,
                    kv,
                    0,
                    &b.pt,
                    0,
                    &b.attn,
                    t * qd,
                    nh,
                    nkv,
                    hdu,
                    pos0 as u32 + t as u32,
                    0,
                );
            }
        }
        rec.barrier();
        rec.mul_sigmoid(&b.attn, &b.g, bt * nh * hdu);
        rec.barrier();
        Self::mm(rec, o, 0, o.m, &b.attn, &b.block, bt);
        rec.barrier();
    }

    fn row_set(&self, r: &RowSeq) -> &SeqSet {
        self.slots[r.slot].as_ref().expect("multi-slot row without a sequence state")
    }

    /// `rec_ple` for the rows of a multi-slot step: the projections and norms run batched, the conv and the history
    /// update per row against that row's sequence.
    fn rec_ple_rows(&self, rec: &mut raptor_vk::Recorder<'_>, p: &GPle) {
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let (eps, _) = self.cpu.eps_base();
        let b = &self.b;
        let rows = &self.rows;
        let bt = rows.len() as u32;
        let (nn, st) = (n as u32, streams as u32);
        let ch = nn * st;
        let (kern, dil) = self.ple_conv;
        let hl = (kern - 1) * dil;
        Self::mm(rec, &p.key, 0, p.key.m, &b.ple_e, &b.ple_key, bt);
        Self::mm(rec, &p.value, 0, p.value.m, &b.ple_e, &b.ple_val, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_key, 0, ch, &p.norm_key, 0, &b.ple_keyn, 0, ch, nn, eps, bt, st);
        rec.rms_norm_groups_io(&b.res, 0, ch, &p.norm_query, 0, &b.ple_qn, 0, ch, nn, eps, bt, st);
        rec.barrier();
        rec.ple_gate(&b.ple_keyn, &b.ple_qn, &b.ple_val, &b.ple_g, nn, st, bt);
        rec.barrier();
        rec.rms_norm_groups_io(&b.ple_g, 0, ch, &p.norm_conv, 0, &b.ple_nrm, 0, ch, nn, eps, bt, st);
        rec.barrier();
        let off = |r: usize| (r * ch as usize) as u64;
        for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
            rec.copy(&b.ple_nrm, off(r), &rs.ple_nrm, 0, ch);
            rec.copy(&b.ple_g, off(r), &rs.ple_g, 0, ch);
            rec.copy(&b.res, off(r), &rs.ple_res, 0, ch);
        }
        rec.barrier();
        for (row, rs) in rows.iter().zip(&self.row_scratch) {
            let hist = &self.row_set(row).ple_hist;
            rec.ple_conv(hist, &rs.ple_nrm, &p.conv, &rs.ple_g, &rs.ple_res, ch, kern, dil, 1);
        }
        rec.barrier();
        // Each sequence's history moves on by its one row: drop the oldest, append the new one.
        for (r, (row, rs)) in rows.iter().zip(&self.row_scratch).enumerate() {
            rec.copy(&rs.ple_res, 0, &b.res, off(r), ch);
            if hl > 1 {
                rec.copy(&self.row_set(row).ple_hist, ch as u64, &rs.ple_tmp, 0, (hl - 1) * ch);
            }
        }
        rec.barrier();
        for (row, rs) in rows.iter().zip(&self.row_scratch) {
            let hist = &self.row_set(row).ple_hist;
            if hl > 1 {
                rec.copy(&rs.ple_tmp, 0, hist, 0, (hl - 1) * ch);
            }
            if hl > 0 {
                rec.copy(&rs.ple_nrm, 0, hist, ((hl - 1) * ch) as u64, ch);
            }
        }
        rec.barrier();
    }

    /// `rec_linear` for the rows of a multi-slot step: projections batched, the conv and DeltaNet step of each row on
    /// its own sequence's states (linear layer `li`).
    fn rec_linear_rows(&self, rec: &mut raptor_vk::Recorder<'_>, l: &GLayer, li: usize) {
        let GMixer::Linear {
            qkvz,
            ba,
            out,
            conv_w,
            dt_bias,
            a,
            norm,
            ..
        } = &l.mixer
        else {
            unreachable!()
        };
        let rows = &self.rows;
        let bt = rows.len() as u32;
        let (eps, _) = self.cpu.eps_base();
        let (kh, vh, sd, k_conv) = self.cpu.ssm_dims();
        let conv_ch = (2 * kh * sd + vh * sd) as u32;
        let (vhu, dn) = (vh as u32, (vh * sd) as u32);
        let b = &self.b;
        Self::mm(rec, qkvz, 0, conv_ch, &b.mixed, &b.qkv_raw, bt);
        Self::mm(rec, qkvz, qkvz.rows_off(conv_ch), qkvz.m - conv_ch, &b.mixed, &b.z, bt);
        Self::mm(rec, ba, 0, vhu, &b.mixed, &b.beta, bt);
        Self::mm(rec, ba, ba.rows_off(vhu), vhu, &b.mixed, &b.alpha, bt);
        rec.barrier();
        for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
            let r = r as u64;
            rec.copy(&b.qkv_raw, r * conv_ch as u64, &rs.qkv_raw, 0, conv_ch);
            rec.copy(&b.alpha, r * vhu as u64, &rs.alpha, 0, vhu);
            rec.copy(&b.beta, r * vhu as u64, &rs.beta, 0, vhu);
        }
        rec.barrier();
        for (row, rs) in rows.iter().zip(&self.row_scratch) {
            let (cs, _) = &self.row_set(row).lin[li];
            rec.ssm_conv_silu_batch(&rs.qkv_raw, conv_w, cs, &rs.qkv_conv, conv_ch, k_conv as u32, 1);
        }
        rec.barrier();
        for (row, rs) in rows.iter().zip(&self.row_scratch) {
            let (_, ss) = &self.row_set(row).lin[li];
            rec.deltanet_step_batch_snap(
                &rs.qkv_conv,
                &rs.alpha,
                &rs.beta,
                dt_bias,
                a,
                ss,
                &rs.dn_out,
                kh as u32,
                vhu,
                sd as u32,
                eps,
                1,
                None,
            );
        }
        rec.barrier();
        for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
            rec.copy(&rs.dn_out, 0, &b.dn_out, r as u64 * dn as u64, dn);
        }
        rec.barrier();
        rec.gated_rms_norm_sigmoid_batch(&b.dn_out, norm, &b.z, &b.dn_norm, vhu, sd as u32, eps, bt);
        rec.barrier();
        Self::mm(rec, out, 0, out.m, &b.dn_norm, &b.block, bt);
        rec.barrier();
    }

    /// `rec_full` for the rows of a multi-slot step: projections batched; RoPE, the KV and indexer-key writes, the
    /// block selection and attention per row, each at its own position in its own sequence's caches (full layer `fi`).
    fn rec_full_rows(&self, rec: &mut raptor_vk::Recorder<'_>, l: &GLayer, fi: usize) {
        let GMixer::Full {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            idx,
            ..
        } = &l.mixer
        else {
            unreachable!()
        };
        let rows = &self.rows;
        let bt = rows.len() as u32;
        let (_, _, n_head, n_kv, hd, n_rot) = self.cpu.dims();
        let (eps, base) = self.cpu.eps_base();
        let b = &self.b;
        let (nh, nkv, hdu) = (n_head as u32, n_kv as u32, hd as u32);
        let (qd, kvd) = (nh * hdu, nkv * hdu);
        Self::mm(rec, q, 0, q.m, &b.mixed, &b.q_full, bt);
        Self::mm(rec, k, 0, k.m, &b.mixed, &b.k, bt);
        Self::mm(rec, v, 0, v.m, &b.mixed, &b.v, bt);
        rec.barrier();
        rec.split_qg_batch(&b.q_full, &b.q, &b.g, nh, hdu, bt);
        rec.barrier();
        rec.rms_norm_heads_batch(&b.q, 0, q_norm, nh, hdu, eps, bt);
        rec.rms_norm_heads_batch(&b.k, 0, k_norm, nkv, hdu, eps, bt);
        rec.barrier();
        for (r, row) in rows.iter().enumerate() {
            let r = r as u64;
            rec.rope(
                &b.q,
                r * qd as u64,
                &b.k,
                r * kvd as u64,
                nh,
                nkv,
                hdu,
                n_rot as u32,
                row.rope as u32,
                base,
                1,
            );
        }
        rec.barrier();
        for (r, row) in rows.iter().enumerate() {
            let r = r as u64;
            let kv = &self.row_set(row).full[fi].0;
            rec.kv_write(
                &b.k,
                r * kvd as u64,
                &b.v,
                r * kvd as u64,
                kv,
                0,
                &b.pt,
                0,
                row.pos as u32,
                kvd,
                hdu,
            );
        }
        rec.barrier();
        let (ih, idim, itop, kpool) = self.cpu.idx_params();
        let top_pool = (itop / kpool.max(1)) as u32;
        let dense_env = std::env::var("RAPTOR_QWEN4_DENSE").is_ok();
        let sparse: Vec<bool> = rows
            .iter()
            .map(|r| idx.is_some() && r.pos + 1 > top_pool as usize * kpool + kpool - 1 && !dense_env)
            .collect();
        let any_sparse = sparse.iter().any(|&x| x);
        if let Some(ix) = idx {
            let (ihu, idu, kp) = (ih as u32, idim as u32, kpool as u32);
            let secs = self.cpu.rope_sections().map(|v| v as u32);
            Self::mm(rec, &ix.k_proj, 0, ix.k_proj.m, &b.mixed, &b.idx_k, bt);
            if any_sparse {
                Self::mm(rec, &ix.q_proj, 0, ix.q_proj.m, &b.mixed, &b.idx_q, bt);
            }
            rec.barrier();
            for (r, row) in rows.iter().enumerate() {
                let (raw, _) = self.row_set(row).full[fi].1.as_ref().expect("indexer caches");
                rec.copy(&b.idx_k, (r * idim) as u64, raw, (row.pos * idim) as u64, idu);
            }
            if any_sparse {
                rec.rms_norm_heads_batch(&b.idx_q, 0, &ix.q_norm, ihu, idu, eps, bt);
            }
            rec.barrier();
            for (r, row) in rows.iter().enumerate() {
                if sparse[r] {
                    // idx_k only serves as the (unused) key operand of the shared rope kernel here.
                    let (qo, ko) = ((r * ih * idim) as u64, (r * idim) as u64);
                    rec.rope(&b.idx_q, qo, &b.idx_k, ko, ihu, 1, idu, n_rot as u32, row.rope as u32, base, 1);
                }
                if (row.pos + 1).is_multiple_of(kpool) {
                    let set = self.row_set(row);
                    let (raw, pooled) = set.full[fi].1.as_ref().expect("indexer caches");
                    rec.idx_pool(
                        raw,
                        &ix.k_norm,
                        pooled,
                        &set.pos3_all,
                        (row.pos / kpool) as u32,
                        1,
                        kp,
                        idu,
                        n_rot as u32,
                        base,
                        eps,
                        [secs[0], secs[1], secs[2]],
                    );
                }
            }
            rec.barrier();
            if any_sparse {
                for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
                    if sparse[r] {
                        rec.copy(&b.idx_q, (r * ih * idim) as u64, &rs.idx_q, 0, ihu * idu);
                        rec.copy(&b.q, r as u64 * qd as u64, &rs.q, 0, qd);
                    }
                }
                rec.barrier();
                let wscale = 1.0 / (idim as f32).sqrt();
                // The rows share the score scratch: one selection at a time.
                for (r, (row, rs)) in rows.iter().zip(&self.row_scratch).enumerate() {
                    if !sparse[r] {
                        continue;
                    }
                    let set = self.row_set(row);
                    let pooled = &set.full[fi].1.as_ref().expect("indexer caches").1;
                    let stride = (set.cap / kpool + 8) as u32;
                    rec.idx_topk(
                        &rs.idx_q,
                        pooled,
                        &b.idx_score,
                        &rs.idx_ids,
                        &rs.idx_cnt,
                        row.pos as u32,
                        kp,
                        top_pool,
                        ihu,
                        idu,
                        stride,
                        wscale,
                        1,
                    );
                    rec.barrier();
                }
            }
        }
        let scale = 1.0 / (hd as f32).sqrt();
        for (r, (row, rs)) in rows.iter().zip(&self.row_scratch).enumerate() {
            let kv = &self.row_set(row).full[fi].0;
            if sparse[r] {
                rec.attn_sparse(
                    &rs.q,
                    kv,
                    0,
                    &b.pt,
                    &rs.idx_ids,
                    &rs.idx_cnt,
                    &rs.attn,
                    nh,
                    nkv,
                    hdu,
                    row.pos as u32,
                    kpool as u32,
                    top_pool,
                    scale,
                    1,
                );
            } else {
                let off = r as u64 * qd as u64;
                rec.attention_swa(&b.q, off, kv, 0, &b.pt, 0, &b.attn, off, nh, nkv, hdu, row.pos as u32, 0);
            }
        }
        rec.barrier();
        if any_sparse {
            for (r, rs) in self.row_scratch.iter().enumerate().take(rows.len()) {
                if sparse[r] {
                    rec.copy(&rs.attn, 0, &b.attn, r as u64 * qd as u64, qd);
                }
            }
            rec.barrier();
        }
        rec.mul_sigmoid(&b.attn, &b.g, bt * qd);
        rec.barrier();
        Self::mm(rec, o, 0, o.m, &b.attn, &b.block, bt);
        rec.barrier();
    }

    /// Router logits and the shared expert (gated) for the FFN input in `mixed`.
    /// Router and shared-expert input projections (one phase).
    fn rec_ffn_in(&self, rec: &mut raptor_vk::Recorder<'_>, l: &GLayer, bt: u32) {
        let b = &self.b;
        Self::mm(rec, &l.router, 0, l.router.m, &b.mixed, &b.router, bt);
        Self::mm(rec, &l.gate_sh, 0, l.gate_sh.m, &b.mixed, &b.sh_g, bt);
        Self::mm(rec, &l.up_sh, 0, l.up_sh.m, &b.mixed, &b.sh_u, bt);
        Self::mm(rec, &l.sg, 0, l.sg.m, &b.mixed, &b.sg, bt);
        rec.barrier();
    }

    fn rec_ffn_dense(&self, rec: &mut raptor_vk::Recorder<'_>, l: &GLayer, bt: u32) {
        let b = &self.b;
        self.rec_ffn_in(rec, l, bt);
        rec.swiglu(&b.sh_g, 0, &b.sh_u, 0, &b.sh_mid, 0, bt * l.gate_sh.m);
        rec.barrier();
        Self::mm(rec, &l.down_sh, 0, l.down_sh.m, &b.sh_mid, &b.sh_out, bt);
        rec.barrier();
        rec.mul_head_sigmoid_batch(&b.sh_out, &b.sg, 1, l.down_sh.m, bt);
        rec.barrier();
    }

    /// Routed experts on the GPU: router top-k, gate/up/down, weighted sum into `moe_up`. Prefill-sized batches use
    /// the expert-grouped matmuls (host-resident layers are first copied wholesale into the VRAM staging buffers).
    /// With `sh` (decode-sized, after `rec_ffn_in`) the shared expert's remaining steps are recorded inside the routed
    /// experts' barrier phases instead of before them, so they overlap the router, lookup and PCIe copies.
    fn rec_routed(
        &self,
        rec: &mut raptor_vk::Recorder<'_>,
        e: &GExp,
        bt: u32,
        il: usize,
        sh: Option<&GLayer>,
        pre: Option<&[Buffer; 3]>,
        pass: graph::Pass,
    ) {
        let b = &self.b;
        debug_assert!(sh.is_none() || bt <= 4);
        let (n_exp, n_used) = self.cpu.n_expert_used();
        let (n, _, _, _, _, _) = self.cpu.dims();
        let (n_exp, n_used, ne) = (n_exp as u32, n_used as u32, n as u32);
        let n_ffe = e.gate.m;
        if let Some(l) = sh {
            rec.swiglu(&b.sh_g, 0, &b.sh_u, 0, &b.sh_mid, 0, bt * l.gate_sh.m);
        }
        rec.moe_topk_softmax_batch(&b.router, &b.top_ids, &b.top_w, n_exp, n_used, 1.0, None, bt);
        rec.barrier();
        if let (Some((buf, _)), 1) = (&self.trace, bt) {
            rec.copy_buf_region(&b.top_ids, 0, buf, (il * 32) as u64, 32);
        }
        // Batched multi-slot decode rows are decode-sized: they always take the cache path below, never the
        // expert-grouped prefill path (which would copy every host-resident expert to VRAM).
        if pass.grouped {
            let stage = self.stage.as_ref().filter(|_| pass.stage);
            let (wg, wu, wd) = match (pre.or(stage), e.in_gtt) {
                (Some(st), true) if pre.is_some() => (&st[0], &st[1], &st[2]),
                (Some(st), true) => {
                    rec.copy_buf_bytes(&e.gate.buf, &st[0], e.g_slice * n_exp as u64);
                    rec.copy_buf_bytes(&e.up.buf, &st[1], e.u_slice * n_exp as u64);
                    (&st[0], &st[1], &st[2])
                }
                _ => (&e.gate.buf, &e.up.buf, &e.down.buf),
            };
            rec.moe_group(&b.top_ids, &b.moe_list, bt * n_used, n_exp, bt);
            rec.barrier();
            let list = Some(&b.moe_list);
            // Stage the down experts alongside the gate/up matmuls; the barrier after gate/up synchronises it.
            if let (Some(st), true, None) = (stage, e.in_gtt, pre) {
                rec.copy_buf_bytes(&e.down.buf, &st[2], e.d_slice * n_exp as u64);
            }
            rec.qmm_grouped(
                e.gate.ty, wg, 0, e.g_slice, &b.mixed, 0, ne, n_used, bt, &b.e_gate, 0, e.gate.k, e.gate.m, n_exp, list, bt,
            );
            rec.qmm_grouped(
                e.up.ty, wu, 0, e.u_slice, &b.mixed, 0, ne, n_used, bt, &b.e_up, 0, e.up.k, e.up.m, n_exp, list, bt,
            );
            rec.barrier();
            if rec
                .quantize_swiglu_q8(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, n_ffe, bt * n_used, e.down.ty, false)
                .is_none()
            {
                rec.swiglu(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, bt * n_used * n_ffe);
                rec.barrier();
            }
            rec.qmm_grouped(
                e.down.ty,
                wd,
                0,
                e.d_slice,
                &b.e_act,
                0,
                n_ffe,
                1,
                bt * n_used,
                &b.e_tmp,
                0,
                e.down.k,
                e.down.m,
                n_exp,
                list,
                bt,
            );
        } else {
            // A full staged tensor is indexed by the original expert number. Its
            // rows never use the LRU map or issue cache fills. Keep the ordinary
            // shared projection ordering even when fill overlap is enabled.
            let cached = e.cache.as_ref().filter(|_| pass.cached && pre.is_none());
            let overlap = pass.overlap && cached.is_some();
            if let Some(l) = sh.filter(|_| !overlap) {
                Self::mm(rec, &l.down_sh, 0, l.down_sh.m, &b.sh_mid, &b.sh_out, bt);
            }
            if let Some(c) = cached {
                let srcs = [&e.gate.buf, &e.up.buf, &e.down.buf];
                let sizes = [e.g_slice, e.u_slice, e.d_slice];
                // Gate and up are copied first; the down copy shares the phase of the gate/up matvecs (it is needed
                // only after the barrier that follows them).
                c.record_head(
                    rec,
                    &b.top_ids,
                    &b.cache_ids,
                    &b.cache_misses,
                    bt * n_used,
                    n_exp,
                    &srcs,
                    &sizes,
                    2,
                    |rec| {
                        if let Some(l) = sh {
                            if overlap {
                                // The shared down projection reads only sh_mid (ready at the top-k
                                // barrier). Issue it alongside the gate/up fills, after resolving IDs.
                                Self::mm(rec, &l.down_sh, 0, l.down_sh.m, &b.sh_mid, &b.sh_out, bt);
                            } else {
                                rec.mul_head_sigmoid_batch(&b.sh_out, &b.sg, 1, l.down_sh.m, bt);
                            }
                        }
                        // Pre-quantize all `bt` rows of `mixed` in this phase so `qmv_id_batch` hits `q8_cache`
                        // after `fill_from(down)` without inserting a barrier that stalls the down copy.
                        if prequantize_for_fill(e.gate.ty, overlap) || prequantize_for_fill(e.up.ty, overlap) {
                            for t in 0..bt {
                                rec.prequantize_q8_deferred(&b.mixed, (t * ne) as u64, ne, 1);
                            }
                        }
                    },
                );
                c.fill_from(rec, &b.cache_misses, bt * n_used, &srcs, &sizes, 2);
            }
            let (ids, wg, wu, wd) = match (cached, pre) {
                (Some(c), _) => (&b.cache_ids, &c.bufs[0], &c.bufs[1], &c.bufs[2]),
                (_, Some(st)) => (&b.top_ids, &st[0], &st[1], &st[2]),
                _ => (&b.top_ids, &e.gate.buf, &e.up.buf, &e.down.buf),
            };
            for t in 0..bt {
                let y_off = (t * n_used * n_ffe) as u64;
                let x_off = (t * ne) as u64;
                rec.qmv_id_batch(
                    e.gate.ty,
                    wg,
                    ids,
                    t * n_used,
                    n_used,
                    &b.mixed,
                    x_off,
                    0,
                    &b.e_gate,
                    y_off,
                    e.gate.k,
                    e.gate.m,
                    e.g_slice,
                );
                rec.qmv_id_batch(
                    e.up.ty,
                    wu,
                    ids,
                    t * n_used,
                    n_used,
                    &b.mixed,
                    x_off,
                    0,
                    &b.e_up,
                    y_off,
                    e.up.k,
                    e.up.m,
                    e.u_slice,
                );
            }
            rec.barrier();
            if let Some(l) = sh.filter(|_| cached.is_none() || overlap) {
                // Both the shared down write and gate/up reads have completed. Delay the sigmoid
                // until here so it cannot invalidate the cached Q8 rows before the matvecs.
                rec.mul_head_sigmoid_batch(&b.sh_out, &b.sg, 1, l.down_sh.m, bt);
            }
            rec.swiglu(&b.e_gate, 0, &b.e_up, 0, &b.e_act, 0, bt * n_used * n_ffe);
            rec.barrier();
            let (dispatches, slots) = down_dispatches(down_batch_enabled(), bt, n_used, (n_ffe, ne), (e.down.k, e.down.m));
            for group in 0..dispatches {
                let first = group * slots;
                rec.qmv_id_batch(
                    e.down.ty,
                    wd,
                    ids,
                    first,
                    slots,
                    &b.e_act,
                    u64::from(first) * u64::from(n_ffe),
                    n_ffe,
                    &b.e_tmp,
                    u64::from(first) * u64::from(ne),
                    e.down.k,
                    e.down.m,
                    e.d_slice,
                );
            }
        }
        rec.barrier();
        rec.add_scaled_id_tokens(&b.moe_up, 0, &b.e_tmp, 0, &b.top_w, ne, 0, n_used, true, bt);
        rec.barrier();
    }

    /// Runs `tokens` (at most `PB`) starting at position `pos0` through all layers; the logits and the final hidden
    /// state of the last token are produced when `want_logits`.
    fn run(&mut self, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<(), EngineError> {
        check_request_control(self.request_control.as_ref(), false)?;
        let inputs: Vec<_> = tokens.iter().enumerate().map(|(i, &t)| self.text_input(t, pos0 + i)).collect();
        self.run_inputs(&inputs, pos0, want_logits, None)
    }

    fn text_input(&self, token: u32, pos: usize) -> Inp {
        Inp {
            emb: self.cpu.embed_row(token),
            hist_tok: token,
            rope: [(pos as i64 + self.delta) as i32; 3],
        }
    }

    /// Runs up to `PB` inputs (token embeddings or image embeddings) starting at cache position `pos0` through all
    /// layers; the logits and final hidden state of the last one are produced when `want_logits`.
    fn run_inputs(&mut self, inputs: &[Inp], pos0: usize, want_logits: bool, greedy: Option<&mut u32>) -> Result<(), EngineError> {
        // Positions up to a few drafted tokens past the chunk may be written (verify, MTP slots). Multi-slot rows
        // live in their own sequences' caches (`forward_multi_slot` sizes those).
        let multi = !self.rows.is_empty();
        debug_assert!(!multi || (self.rows.len() == inputs.len() && want_logits && self.vbt == 0));
        check_request_control(self.request_control.as_ref(), multi)?;
        if self.lent > 0 && inputs.len() <= self.pb_base {
            self.unlend()?; // the long prompt is done: the expert caches get their VRAM back
        }
        if !multi {
            self.ensure_cap(pos0 + inputs.len() + 8)?;
        }
        let tokens = inputs;
        let bt = tokens.len() as u32;
        debug_assert!(!tokens.is_empty() && tokens.len() <= self.pb);
        let t_start = std::time::Instant::now();
        let mut laps = [0f64; 8];
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let ctx = Arc::clone(&self.ctx);
        let mut res = Vec::with_capacity(tokens.len() * streams * n);
        let mut ple_embs = Vec::with_capacity(tokens.len());
        for (i, inp) in tokens.iter().enumerate() {
            if multi {
                // Each row extends its own sequence's token history (the PLE n-gram hash reads it).
                let row = self.rows[i];
                let set = self.slots[row.slot].as_mut().expect("multi-slot row without a sequence state");
                self.cpu.swap_state(&mut set.cpu);
                let e = self.cpu.begin_input(inp.hist_tok, row.pos, inp.rope);
                self.cpu.swap_state(&mut set.cpu);
                ple_embs.push(e?);
            }
            if inp.emb.len() != n {
                return Err(EngineError::Unsupported("input embedding width does not match the model".into()));
            }
            for _ in 0..streams {
                res.extend_from_slice(&inp.emb);
            }
        }
        // RoPE positions of the chunk: plain split-half rotation while they are one consecutive run of equal
        // triples (all text), the multimodal kernel otherwise.
        let first = tokens[0].rope[0] as i64;
        self.chunk_rope0 = first;
        self.chunk_mrope = tokens.iter().enumerate().any(|(i, t)| t.rope != [(first + i as i64) as i32; 3]);
        let triples: Vec<i32> = tokens.iter().flat_map(|t| t.rope).collect();
        // Prefill computes the PLE embeddings of the whole chunk in one parallel pass: the n-gram table reads are
        // random and dominated by their latency, so overlapping all tokens beats one parallel region per token.
        let batch_pe: Option<Vec<f32>> = if multi {
            None
        } else {
            let hist: Vec<(u32, [i32; 3])> = tokens.iter().map(|inp| (inp.hist_tok, inp.rope)).collect();
            self.cpu
                .begin_inputs_batch(&hist, pos0, self.plain_rdna4 && std::env::var_os("RAPTOR_PLE_PARALLEL").is_none())?
        };
        laps[0] = t_start.elapsed().as_secs_f64(); // CPU: PLE gather, embeddings
                                                   // Decode-sized chunks put their small inputs into the same command buffer; prefill chunks upload them first.
        let small = bt <= 4;
        let mut pe: Vec<f32> = Vec::new();
        if self.ple_layer.is_some() {
            if let Some(flat) = batch_pe {
                pe = flat;
            } else {
                for e in &ple_embs {
                    pe.extend_from_slice(e.as_deref().unwrap_or(&[]));
                }
            }
        }
        if !small {
            ctx.upload(&self.b.rope_pos, 0, bytemuck::cast_slice(&triples)).map_err(be)?;
            if !multi {
                ctx.upload(&self.b.pos3_all, (pos0 * 12) as u64, bytemuck::cast_slice(&triples))
                    .map_err(be)?;
            }
            ctx.upload(&self.b.res, 0, bytemuck::cast_slice(&res)).map_err(be)?;
            if self.ple_layer.is_some() {
                ctx.upload(&self.b.ple_e, 0, bytemuck::cast_slice(&pe)).map_err(be)?;
            }
        }
        let lim = std::env::var("RAPTOR_QWEN4_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        let n_layers = self.layers.len().min(lim);
        let (n_exp, n_used) = self.cpu.n_expert_used();
        let overlap = fill_overlap_enabled();
        // CPU readback scratch is dead on GPU-only graphs.
        let cpu_layers = self.layers.iter().any(|l| l.exp.is_none());
        let cpu_rows = if cpu_layers { tokens.len() } else { 0 };
        let mut ffn_in = vec![0f32; cpu_rows * n];
        let mut router = vec![0f32; cpu_rows * n_exp];
        laps[1] = t_start.elapsed().as_secs_f64(); // uploads done
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(defer_barriers());
        if multi {
            for (row, t) in self.rows.iter().zip(triples.chunks_exact(3)) {
                let set = self.slots[row.slot].as_ref().expect("multi-slot row without a sequence state");
                rec.update(&set.pos3_all, (row.pos * 12) as u64, bytemuck::cast_slice(t));
            }
        }
        if small {
            rec.update(&self.b.rope_pos, 0, bytemuck::cast_slice(&triples));
            if !multi {
                rec.update(&self.b.pos3_all, (pos0 * 12) as u64, bytemuck::cast_slice(&triples));
            }
            rec.update(&self.b.res, 0, bytemuck::cast_slice(&res));
            if self.ple_layer.is_some() {
                rec.update(&self.b.ple_e, 0, bytemuck::cast_slice(&pe));
            }
        }
        let split_at = std::env::var("RAPTOR_QWEN4_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(if self.plain_rdna4 { 5 } else { 10 });
        let split_every = std::env::var("RAPTOR_QWEN4_PREFILL_SPLIT")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(8);
        // Prefill chunks over host-resident layers: the copy queue stages the experts of host layer k into set k % 2,
        // two layers ahead, so the PCIe copy runs alongside the compute instead of stalling it (`qwen4_stage_overlap`).
        // Main sync point `base + k + 1` marks host layer k's matmuls done (its set free again); copy point `cvals[k % 2]`
        // marks its experts staged.
        self.graph.prepare(
            &ctx,
            &self.layers[..n_layers],
            graph::Chunk {
                rows: tokens.len(),
                used: n_used,
                ids: crate::expert_cache::MAX_IDS,
                wide_ids: crate::expert_cache::MAX_IDS_LIMIT,
                split: split_at,
                every: split_every,
                multi,
                verify: self.vbt >= 2,
                replay: self.vbt >= 2 && self.replay_block.is_some(),
                logits: want_logits,
                collect: self.collect_from.is_some(),
                overlap,
                async_copy: !small
                    && !multi
                    && !cpu_layers
                    && self.stage.is_some()
                    && self.stage2.is_some()
                    && ctx.has_copy_queue()
                    && rec.can_split(),
                seed: self.plain_rdna4 && self.lent == 0 && n_exp <= 256,
            },
            self.keep_staged,
        )?;
        let attention = if multi {
            graph::Attention::default()
        } else {
            self.attention_plan(pos0, tokens.len())
        };
        // Invalidate before recording, including synchronous copies, so an
        // interrupted submission can never publish stale or partial weights.
        if self.keep_staged && !small && self.graph.overwrites_stages() {
            self.staged_layers = [None; 2];
        }
        let host = &self.graph.copies;
        let stage_sets: [Option<&[Buffer; 3]>; 2] = [self.stage.as_ref(), self.stage2.as_ref()];
        let base = if host.is_empty() {
            0
        } else {
            ctx.reserve_main_points(host.len() as u64)
        };
        let _points = MainPoints(&ctx, base + host.len() as u64, !host.is_empty());
        let issue = |k: usize, wait_main: u64| -> Result<u64, EngineError> {
            let e = self.layers[host[k]].exp.as_ref().expect("host layer");
            let st = stage_sets[k % 2].expect("staging set");
            let ne = n_exp as u64;
            ctx.copy_async(
                &[
                    (&e.gate.buf, &st[0], e.g_slice * ne),
                    (&e.up.buf, &st[1], e.u_slice * ne),
                    (&e.down.buf, &st[2], e.d_slice * ne),
                ],
                wait_main,
            )
            .map_err(be)
        };
        let mut cvals = [0u64; 2];
        for (k, signal) in cvals.iter_mut().enumerate().take(host.len()) {
            check_request_control(self.request_control.as_ref(), multi)?;
            *signal = issue(k, 0)?;
        }
        let mut host_k = 0usize;
        // True while the previous layer's routed experts came from the CPU and still have to be folded in.
        let mut pending_cpu = false;
        let (nn, st) = (n as u32, streams as u32);
        for (il, &pass) in self.graph.passes.iter().enumerate() {
            check_request_control(self.request_control.as_ref(), multi)?;
            let l = &self.layers[il];
            if pass.split && small {
                // The GPU starts on the first layers while the rest is still being recorded.
                rec.split().map_err(be)?;
            } else if pass.split {
                // A full prefill chunk is one long GPU job; amdgpu kills jobs that run past its hang timeout (2 s by
                // default), which a 2048-token chunk deep into a long prompt can reach on mid-range cards (issue #8).
                if rec.can_split() {
                    rec.split().map_err(be)?;
                } else {
                    // Profiling, or a driver without push descriptors.
                    rec.finish_and_wait().map_err(be)?;
                    rec = ctx.try_begin().map_err(be)?;
                    rec.set_defer_barriers(defer_barriers());
                }
                check_request_control(self.request_control.as_ref(), multi)?;
            }
            if pending_cpu {
                rec.hc_combine_add_batch(&self.b.res, &self.b.sh_out, &self.b.moe_up, &self.b.inj_f, nn, st, bt);
                rec.barrier();
                pending_cpu = false;
            }
            if let Some(p) = &l.ple {
                if multi {
                    self.rec_ple_rows(&mut rec, p);
                } else {
                    self.rec_ple(&mut rec, p, bt);
                }
            }
            self.rec_hc_mix(&mut rec, &l.hc_attn, &self.b.inj_a, bt);
            match pass.mixer {
                graph::LINEAR_ROWS => self.rec_linear_rows(&mut rec, l, pass.state),
                graph::LINEAR_SINGLE => self.rec_linear(&mut rec, l, bt, None),
                graph::LINEAR_SNAPSHOT => {
                    let snap = &self.ver.as_ref().expect("verify state").snaps[pass.state];
                    self.rec_linear(&mut rec, l, bt, Some(snap));
                }
                graph::LINEAR_REPLAY => {
                    let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer else {
                        return Err(EngineError::Backend("invalid Qwen4 replay layer".into()));
                    };
                    let (cs, ss) = &self.ver.as_ref().expect("verify state").snaps[pass.state];
                    rec.copy_buf_region(conv_state, 0, cs, 0, conv_state.size());
                    rec.copy_buf_region(ssm_state, 0, ss, 0, ssm_state.size());
                    rec.barrier();
                    self.rec_linear(&mut rec, l, bt, None);
                }
                graph::FULL_ROWS => self.rec_full_rows(&mut rec, l, pass.state),
                graph::FULL_SINGLE => self.rec_full(&mut rec, l, pos0, bt, self.chunk_rope0 as u32, self.chunk_mrope, &attention),
                _ => return Err(EngineError::Backend("invalid Qwen4 mixer dispatch".into())),
            }
            rec.hc_combine_batch(&self.b.res, &self.b.block, &self.b.inj_a, nn, st, bt);
            rec.barrier();
            if !pass.ffn {
                break; // nothing after the last mixer feeds the state
            }
            self.rec_hc_mix(&mut rec, &l.hc_ffn, &self.b.inj_f, bt);
            let fused = pass.fused;
            if fused {
                self.rec_ffn_in(&mut rec, l, bt);
            } else {
                self.rec_ffn_dense(&mut rec, l, bt);
            }
            match &l.exp {
                Some(e) => {
                    let pre = if host.get(host_k) == Some(&il) {
                        // The part from here waits for this layer's copy and, once done, frees its set.
                        rec.split().map_err(be)?;
                        check_request_control(self.request_control.as_ref(), multi)?;
                        rec.set_submit_sync(cvals[host_k % 2], base + host_k as u64 + 1);
                        Some(stage_sets[host_k % 2].expect("staging set"))
                    } else {
                        None
                    };
                    let retained = if self.keep_staged && e.in_gtt && !pass.grouped {
                        self.staged_layers
                            .iter()
                            .position(|&layer| layer == Some(il))
                            .and_then(|slot| stage_sets[slot])
                    } else {
                        None
                    };
                    self.rec_routed(&mut rec, e, bt, il, fused.then_some(l), pre.or(retained), pass);
                    // Only the last prefill chunk can benefit. The list is still
                    // live, and the copy queue cannot reuse this set until the
                    // next split. Never stage extra bytes from host for seeding.
                    if pass.seed {
                        if let (Some(cache), Some(st)) = (&e.cache, pre.or(self.stage.as_ref())) {
                            rec.moe_cache_seed(&self.b.moe_list, &cache.state, &self.b.cache_misses, n_exp as u32, cache.slots);
                            rec.barrier();
                            cache.fill_from(
                                &mut rec,
                                &self.b.cache_misses,
                                cache.slots,
                                &[&st[0], &st[1], &st[2]],
                                &[e.g_slice, e.u_slice, e.d_slice],
                                0,
                            );
                            rec.barrier();
                        }
                    }
                    if pre.is_some() {
                        if host_k + 2 < host.len() {
                            check_request_control(self.request_control.as_ref(), multi)?;
                            cvals[host_k % 2] = issue(host_k + 2, base + host_k as u64 + 1)?;
                        }
                        host_k += 1;
                    }
                    rec.hc_combine_add_batch(&self.b.res, &self.b.sh_out, &self.b.moe_up, &self.b.inj_f, nn, st, bt);
                    rec.barrier();
                }
                None => {
                    rec.finish_and_read(&mut [
                        (&self.b.mixed, 0, bytemuck::cast_slice_mut(&mut ffn_in)),
                        (&self.b.router, 0, bytemuck::cast_slice_mut(&mut router)),
                    ])
                    .map_err(be)?;
                    check_request_control(self.request_control.as_ref(), multi)?;
                    let moe = self.cpu.ffn_routed_batch(il, &ffn_in, &router, tokens.len());
                    check_request_control(self.request_control.as_ref(), multi)?;
                    ctx.upload(&self.b.moe_up, 0, bytemuck::cast_slice(&moe)).map_err(be)?;
                    rec = ctx.try_begin().map_err(be)?;
                    rec.set_defer_barriers(defer_barriers());
                    pending_cpu = true;
                }
            }
        }
        if pending_cpu {
            rec.hc_combine_add_batch(&self.b.res, &self.b.sh_out, &self.b.moe_up, &self.b.inj_f, nn, st, bt);
            rec.barrier();
        }
        check_request_control(self.request_control.as_ref(), multi)?;
        let hw = (st * nn) as usize; // floats of one 4-stream residual row
        if multi {
            // Multi-slot step: head and logits for every row.
            let nv = self.n_vocab;
            let lb = self.row_logits_buf.as_ref().expect("multi-slot scratch");
            self.rec_hc_mix(&mut rec, &self.head, &self.b.inj_a, bt);
            Self::mm(&mut rec, &self.output, 0, self.output.m, &self.b.mixed, lb, bt);
            rec.barrier();
            let mut lg = std::mem::take(&mut self.row_logits);
            lg.resize(bt as usize * nv, 0.0);
            rec.finish_and_read(&mut [(lb, 0, bytemuck::cast_slice_mut(&mut lg))]).map_err(be)?;
            self.row_logits = lg;
            return Ok(());
        }
        if self.vbt >= 2 {
            // Verify chunk: head and logits for every row (batched), plus the residual rows for the MTP head.
            let nv = self.n_vocab;
            let v = self.ver.as_ref().expect("verify state");
            self.rec_hc_mix(&mut rec, &self.head, &self.b.inj_a, bt);
            let o = &self.output;
            Self::mm(&mut rec, o, 0, o.m, &self.b.mixed, &v.vlogits, bt);
            rec.barrier();
            for r in 0..bt {
                rec.argmax_at(&v.vlogits, r as u64 * nv as u64, &v.vargmax, r, nv as u32);
            }
            rec.barrier();
            let mut lg = vec![0f32; if self.vlogits_out { bt as usize * nv } else { 0 }];
            let mut am = vec![0u32; bt as usize];
            let mut rows = vec![0f32; bt as usize * hw];
            let mut reads: Vec<(&Buffer, u64, &mut [u8])> = vec![
                (&v.vargmax, 0, bytemuck::cast_slice_mut(&mut am)),
                (&self.b.res, 0, bytemuck::cast_slice_mut(&mut rows)),
            ];
            if self.vlogits_out {
                reads.push((&v.vlogits, 0, bytemuck::cast_slice_mut(&mut lg)));
            }
            rec.finish_and_read(&mut reads).map_err(be)?;
            self.vout = (lg, am, rows);
            return Ok(());
        }
        let mut collected_rows: Option<(usize, Vec<f32>)> = None;
        if let Some(from) = self.collect_from.filter(|&f| f < bt as usize) {
            // Prefill tail for the MTP drafter: copy the residual rows `from..bt` into `e_tmp` (dead after the
            // layer loop), saving the 32 MiB a dedicated `rows_buf` would keep allocated.
            let cnt = bt as usize - from;
            rec.copy(&self.b.res, (from * hw) as u64, &self.b.e_tmp, 0, (cnt * hw) as u32);
            rec.barrier();
            collected_rows = Some((cnt, vec![0f32; cnt * hw]));
        }
        if want_logits {
            // Only the last token needs the head: move its residual into slot 0 and mix that single row.
            if bt > 1 {
                rec.copy(&self.b.res, ((bt - 1) * st * nn) as u64, &self.b.res, 0, st * nn);
                rec.barrier();
            }
            self.rec_hc_mix(&mut rec, &self.head, &self.b.inj_a, 1);
            let o = &self.output;
            rec.qmv(o.ty, &o.buf, 0, &self.b.mixed, 0, &self.b.logits, 0, o.k, o.m);
            rec.barrier();
            laps[6] = t_start.elapsed().as_secs_f64(); // everything recorded
            let mut tr_ids = [0u32; 64 * 8];
            if self.want_h {
                self.h_last.resize(hw, 0.0);
            }
            let mut reads: Vec<(&Buffer, u64, &mut [u8])> = if let Some(token) = greedy {
                // The last routed layer has consumed top_ids. Its first word can
                // carry the greedy result instead of downloading the vocabulary.
                debug_assert!(bt == 1 && !self.want_h && collected_rows.is_none());
                rec.argmax(&self.b.logits, 0, &self.b.top_ids, self.n_vocab as u32);
                rec.barrier();
                vec![(&self.b.top_ids, 0, bytemuck::bytes_of_mut(token))]
            } else {
                vec![
                    (&self.b.mixed, 0, bytemuck::cast_slice_mut(&mut self.hidden)),
                    (&self.b.logits, 0, bytemuck::cast_slice_mut(&mut self.logits)),
                ]
            };
            if let (Some((buf, _)), 1) = (&self.trace, bt) {
                reads.push((buf, 0, bytemuck::cast_slice_mut(&mut tr_ids)));
            }
            if self.want_h {
                reads.push((&self.b.res, 0, bytemuck::cast_slice_mut(&mut self.h_last)));
            }
            if let Some((_, rows)) = &mut collected_rows {
                reads.push((&self.b.e_tmp, 0, bytemuck::cast_slice_mut(rows)));
            }
            rec.finish_and_read(&mut reads).map_err(be)?;
            if let Some((_, rows)) = collected_rows.take() {
                self.collected = rows;
            }
            if let (Some((_, f)), 1) = (&mut self.trace, bt) {
                use std::io::Write;
                for il in 0..n_layers {
                    let ids = &tr_ids[il * 8..il * 8 + 8];
                    let _ = writeln!(f, "{} {}", il, ids.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" "));
                }
                let _ = f.flush();
            }
            laps[7] = t_start.elapsed().as_secs_f64(); // GPU ran the rest, logits read back
            if let (Some((acc, cnt)), 1) = (&mut self.prof, bt) {
                for i in 0..8 {
                    acc[i] += laps[i];
                }
                *cnt += 1;
                if *cnt % 32 == 0 {
                    let n_exp_cfg = self.cpu.n_expert_used().0;
                    let (mut hits, mut misses) = (0u64, 0u64);
                    for l in &self.layers {
                        if let Some(c) = l.exp.as_ref().and_then(|e| e.cache.as_ref()) {
                            let (h, m) = c.stats(&self.ctx, n_exp_cfg);
                            hits += h;
                            misses += m;
                        }
                    }
                    if hits + misses > 0 {
                        eprintln!(
                            "expert cache: {:.1}% hits ({hits} hits, {misses} misses)",
                            hits as f64 * 100.0 / (hits + misses) as f64
                        );
                    }
                    let a = |i: usize| acc[i] / *cnt as f64 * 1e3;
                    let (d, bar) = (
                        raptor_vk::DISPATCHES.swap(0, std::sync::atomic::Ordering::Relaxed),
                        raptor_vk::BARRIERS.swap(0, std::sync::atomic::Ordering::Relaxed),
                    );
                    eprintln!("dispatches/token {:.0}, barriers/token {:.0}", d as f64 / 32.0, bar as f64 / 32.0);
                    eprintln!(
                        "prof/token ms: cpu-embed {:.2} | upload {:.2} | record {:.2} | gpu+readback {:.2} | total {:.2}",
                        a(0),
                        a(1) - a(0),
                        a(6) - a(1),
                        a(7) - a(6),
                        a(7)
                    );
                }
            }
            if std::env::var("RAPTOR_QWEN4_TOP").is_ok() {
                let l = &self.logits;
                let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx + l.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
                let mut idx: Vec<usize> = (0..l.len()).collect();
                idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
                let top: Vec<String> = idx[..6].iter().map(|&i| format!("{i}:{:.3}", l[i] - lse)).collect();
                eprintln!("TOP pos={} {}", pos0 + tokens.len() - 1, top.join(" "));
                let h = &self.hidden;
                eprintln!("HID l2={:.4} {:?}", h.iter().map(|v| v * v).sum::<f32>().sqrt(), &h[..6]);
            }
        } else {
            match &mut collected_rows {
                Some((_, rows)) => rec.finish_and_read(&mut [(&self.b.e_tmp, 0, bytemuck::cast_slice_mut(rows))]),
                None => rec.finish_and_wait(),
            }
            .map_err(be)?;
            if let Some((_, rows)) = collected_rows.take() {
                self.collected = rows;
            }
        }
        // Both finish paths above fence all work, including the copy queue
        // waits. On cancellation or error no new slot identity is published.
        if self.keep_staged && !host.is_empty() && host_k == host.len() {
            self.staged_layers = completed_stages(host);
            if std::env::var_os("RAPTOR_MEASURE").is_some() {
                eprintln!("raptor: retained staged expert layers {:?}", self.staged_layers);
            }
        }
        Ok(())
    }
}

fn completed_stages(copies: &[usize]) -> [Option<usize>; 2] {
    let mut layers = [None; 2];
    for (i, &layer) in copies.iter().enumerate().rev().take(2) {
        layers[i % 2] = Some(layer);
    }
    layers
}

#[test]
fn retained_experts_follow_copy_queue_order() {
    assert_eq!(completed_stages(&[]), [None, None]);
    assert_eq!(completed_stages(&[7]), [Some(7), None]);
    assert_eq!(completed_stages(&[2, 4, 9]), [Some(9), Some(4)]);
    assert_eq!(completed_stages(&[2, 4, 9, 15]), [Some(9), Some(15)]);
}

impl Executor for Qwen4VkExec {
    fn set_request_control(&mut self, control: Option<crate::engine::RequestControl>) {
        self.request_control = control;
    }

    fn has_interruptible_prefill(&self) -> bool {
        // CPU-routed experts process a whole tile without an internal cancellation point.
        self.layers.iter().all(|layer| layer.exp.is_some())
    }

    fn take_layer_loads(&mut self) -> Vec<crate::engine::profile::LayerLoad> {
        std::mem::take(&mut self.layer_loads)
    }

    fn expert_window(&self) -> Option<(usize, usize)> {
        // Replanning, lending and allocation failures can all change this live
        // minimum independently of the requested number of slots.
        let slots = self
            .layers
            .iter()
            .filter_map(|l| match &l.exp {
                Some(e) if !e.in_gtt => None,
                Some(e) => Some(e.cache.as_ref().map_or(0, |c| c.slots as usize)),
                None => Some(0),
            })
            .min()?;
        Some((slots, self.cpu.n_expert_used().1))
    }

    fn draft_memory(&self) -> crate::engine::profile::DraftMemory {
        crate::engine::profile::DraftMemory {
            native_policy: self.mtp.as_ref().map(|m| {
                let window = self.expert_window();
                let fixed = crate::draft_gate::fixed_depth();
                let auto = crate::draft_gate::automatic();
                crate::engine::profile::NativePolicy {
                    mode: if fixed.is_some() {
                        "Fixed"
                    } else if auto {
                        "Automatic"
                    } else {
                        "Legacy"
                    },
                    max_depth: if let Some(k) = fixed {
                        k.min(self.ver_cap)
                    } else if auto {
                        crate::draft_gate::safe_depth(self.ver_cap, window)
                    } else {
                        self.ver_cap
                    },
                    cache_slots: window.map(|(slots, _)| slots),
                    head_slots: m.layer.exp.as_ref().and_then(|e| e.cache.as_ref()).map_or(0, |c| c.slots as usize),
                }
            }),
            mtp_device_bytes: self.mtp.as_ref().map(|m| m.device_bytes_at_load),
            mtp_host_expert_bytes: self.mtp.as_ref().and_then(|m| m.layer.exp.as_ref()).map(|ex| {
                [&ex.gate, &ex.up, &ex.down]
                    .iter()
                    .map(|w| w.buf.size() - w.buf.device_size())
                    .sum()
            }),
            verify_device_bytes: self.ver.as_ref().map(|v| {
                v.ple_snap.device_size()
                    + v.vlogits.device_size()
                    + v.vargmax.device_size()
                    + v.snaps.iter().map(|(a, b)| a.device_size() + b.device_size()).sum::<u64>()
            }),
            ..Default::default()
        }
    }

    fn allocation(&self) -> Option<crate::engine::Allocation> {
        let weights = self.fixed_weights + self.expert_bytes();
        let kv = self.context_bytes();
        Some(crate::engine::Allocation {
            weights,
            kv,
            scratch: Some(self.ctx.device_buffer_bytes().saturating_sub(weights + kv)),
            gpu_layers: self.gs.place.iter().filter(|&&p| p == Place::Resident).count(),
            total_layers: self.layers.len(),
            estimated: false,
        })
    }

    fn expert_cache_layers(&self) -> Vec<(usize, crate::expert_cache::CacheTotals)> {
        let n = self.cpu.n_expert_used().0;
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(i, layer)| {
                let cache = layer.exp.as_ref()?.cache.as_ref()?;
                let mut counts = crate::expert_cache::CacheTotals::default();
                cache.add_to(&mut counts, &self.ctx, n);
                Some((i, counts))
            })
            .collect()
    }

    fn kv_capacity(&self) -> Option<usize> {
        Some(self.cap)
    }
    fn reserve_context(&mut self, tokens: usize, fresh: bool) -> Result<(), EngineError> {
        let want = self.tier_for(tokens + 8);
        if want > self.cap {
            self.grow(want)
        } else if fresh && self.shrink_on && want < self.cap && !self.slot_mode() {
            self.shrink(want)
        } else {
            Ok(())
        }
    }
    fn idle_shrink_target(&self) -> Option<(usize, u64)> {
        // close_slot / abort_pending free their sequence state before the batch drains.
        // A remaining slot still owns KV; never force it out of slot mode.
        if !self.shrink_on || self.cap <= self.cap_base || self.slot_mode() {
            return None;
        }
        let base = self.tier_for(8); // same target as reserve_context(0, true)
        let grace_ms = idle_grace_ms(std::env::var("RAPTOR_QWEN4_IDLE_SHRINK_MS").ok().as_deref());
        (self.cap > base && grace_ms != 0).then_some((base, grace_ms))
    }
    fn name(&self) -> String {
        "Vulkan (qwen4exp)".into()
    }

    fn supports_hybrid_slots(&self) -> bool {
        true
    }

    fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
        if self.slots.len() <= id {
            self.slots.resize_with(id + 1, || None);
        }
        if self.slots[id].is_some() {
            return Ok(true);
        }
        match self.new_seq(slot_cap0().min(self.max_ctx)) {
            Ok(set) => {
                if set.gtt {
                    eprintln!("raptor: qwen4exp slot {id} state is in GTT (VRAM full): its attention will be slower");
                }
                self.slots[id] = Some(set);
                Ok(true)
            }
            Err(e) => {
                eprintln!("raptor: qwen4exp slot {id} state not allocated: {e}");
                Ok(false)
            }
        }
    }

    // Saving and loading exchange buffer handles: `save` after a slot's prefill hands it the working set (and the
    // fresh set it was allocated with becomes the working one), `load` / `save` around a single-slot step swap its
    // set in and back out.
    fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
        let mut set = self
            .slots
            .get_mut(id)
            .and_then(Option::take)
            .ok_or_else(|| EngineError::Backend(format!("qwen4exp slot {id} not allocated")))?;
        self.swap_seq(&mut set);
        self.slots[id] = Some(set);
        Ok(())
    }

    fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
        self.slot_state_save(id)
    }

    fn park_sequence(&mut self, id: usize, len: usize) -> Result<bool, EngineError> {
        if len == 0 || len > self.cap {
            return Ok(false);
        }
        let cap = len.next_multiple_of(16);
        if !crate::gpu_mem::host_has_room(self.parked_seq_bytes(cap)) {
            return Ok(false);
        }
        let Ok(mut set) = self.new_seq_in(cap, true, None) else {
            return Ok(false);
        };
        self.copy_seq(&set, true)?;
        set.cpu = self.cpu.state_clone();
        if self.parked.len() <= id {
            self.parked.resize_with(id + 1, || None);
        }
        self.parked[id] = Some((len, set));
        Ok(true)
    }

    fn unpark_sequence(&mut self, id: usize) -> Result<bool, EngineError> {
        let Some((len, set)) = self.parked.get_mut(id).and_then(Option::take) else {
            return Ok(false);
        };
        self.ensure_cap(len + 1)?;
        self.copy_seq(&set, false)?;
        let mut cpu = set.cpu;
        self.cpu.swap_state(&mut cpu);
        self.pending_mtp_warm.clear();
        Ok(true)
    }

    fn drop_parked(&mut self, id: usize) {
        if let Some(p) = self.parked.get_mut(id) {
            *p = None;
        }
    }

    fn parked_bytes(&self) -> u64 {
        self.parked
            .iter()
            .flatten()
            .map(|(_, s)| {
                let b = |x: &Buffer| x.size();
                s.full
                    .iter()
                    .map(|(kv, ix)| b(kv) + ix.as_ref().map_or(0, |(r, p)| b(r) + b(p)))
                    .chain(s.lin.iter().map(|(c, m)| b(c) + b(m)))
                    .sum::<u64>()
                    + b(&s.pos3_all)
                    + b(&s.ple_hist)
            })
            .sum()
    }

    fn slot_state_free(&mut self, id: usize) {
        if let Some(s) = self.slots.get_mut(id) {
            *s = None;
        }
    }

    fn forward_multi_slot(&mut self, steps: &[SlotStep<'_>]) -> Result<Option<Vec<Vec<f32>>>, EngineError> {
        if steps.is_empty() || steps.iter().any(|s| !matches!(self.slots.get(s.rec_slot), Some(Some(_)))) {
            return Ok(None);
        }
        for s in steps {
            self.ensure_slot_cap(s.rec_slot, s.pos + 8)?;
        }
        self.ensure_row_scratch()?;
        let nv = self.n_vocab;
        let mut out = Vec::with_capacity(steps.len());
        // The VRAM expert caches of host-resident layers serve up to `MAX_IDS_LIMIT` routed ids per step, limited by
        // the smallest cache's slot count: a group wider than that would read those layers' experts over PCIe
        // (8 rows uncached: ~170 ms per step instead of ~2 x 22 ms). Without any cache, keep the 32-id grouping.
        let n_used = self.cpu.n_expert_used().1.max(1);
        let cache_slots = self
            .layers
            .iter()
            .filter_map(|l| l.exp.as_ref()?.cache.as_ref())
            .map(|c| c.slots as usize)
            .min()
            .unwrap_or(crate::expert_cache::MAX_IDS);
        let max_ids = crate::expert_cache::MAX_IDS_LIMIT.min(cache_slots);
        let group_rows = (max_ids / n_used).clamp(1, MAX_ROWS.min(self.pb));
        for group in steps.chunks(group_rows) {
            self.rows = group
                .iter()
                .map(|s| RowSeq {
                    slot: s.rec_slot,
                    pos: s.pos,
                    rope: (s.pos as i64 + s.rope_delta) as i32,
                })
                .collect();
            let inputs: Vec<Inp> = group
                .iter()
                .zip(&self.rows)
                .map(|(s, r)| Inp {
                    emb: self.cpu.embed_row(s.token),
                    hist_tok: s.token,
                    rope: [r.rope; 3],
                })
                .collect();
            let r = self.run_inputs(&inputs, 0, true, None);
            self.rows.clear();
            r?;
            out.extend(self.row_logits.chunks_exact(nv).take(group.len()).map(<[f32]>::to_vec));
        }
        Ok(Some(out))
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        self.pending_mtp_warm.clear();
        self.cpu.reset_state();
        self.ctx
            .upload(&self.b.ple_hist, 0, &vec![0u8; self.b.ple_hist.size() as usize])
            .map_err(be)?;
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                for st in [conv_state, ssm_state] {
                    let z = vec![0u8; st.size() as usize];
                    self.ctx.upload(st, 0, &z).map_err(be)?;
                }
            }
        }
        Ok(())
    }

    fn forward_argmax(&mut self, token: u32, pos: usize, _page_table: &[u32]) -> Result<Option<u32>, EngineError> {
        // The diagnostic needs full logits and hidden state. Return before
        // advancing the recurrent state so the caller can take the usual path.
        if std::env::var_os("RAPTOR_QWEN4_TOP").is_some() || self.collect_from.is_some() {
            return Ok(None);
        }
        let input = self.text_input(token, pos);
        let mut next = 0;
        self.run_inputs(&[input], pos, true, Some(&mut next))?;
        Ok(Some(next))
    }

    fn forward(&mut self, token: u32, pos: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.want_h = out.hidden && out.logits;
        let r = self.run(&[token], pos, out.logits);
        self.want_h = false;
        r
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        check_request_control(self.request_control.as_ref(), false)?;
        if std::env::var("RAPTOR_QWEN4_NOBATCH").is_ok() {
            for (i, &t) in tokens.iter().enumerate() {
                self.run(&[t], pos0 + i, out.logits && i + 1 == tokens.len())?;
            }
            return Ok(());
        }
        let lent = self.lend_for(tokens.len())?;
        let mut at = 0;
        let mut r = Ok(());
        while at < tokens.len() {
            let end = (at + self.pb).min(tokens.len());
            let last = end == tokens.len();
            self.want_h = last && out.hidden && out.logits;
            r = self
                .run(&tokens[at..end], pos0 + at, last && out.logits)
                .and_then(|()| check_request_control(self.request_control.as_ref(), false));
            self.want_h = false;
            if r.is_err() {
                break;
            }
            at = end;
        }
        if lent && r.is_err() {
            self.unlend()?;
        }
        r
    }

    fn forward_verify_logits(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>, EngineError> {
        Ok(self.verify(tokens, pos0, true)?.then(|| self.verify_rows()))
    }

    fn lookup_block_rows(&self) -> usize {
        self.block_rows
    }

    fn forward_verify_argmax(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>, EngineError> {
        Ok(self
            .verify(tokens, pos0, false)?
            .then(|| (self.vout.1.clone(), self.verify_rows().1)))
    }

    fn forward_verify2(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<([Vec<f32>; 2], [Vec<f32>; 2])>, EngineError> {
        if !self.verify(&tokens, pos0, true)? {
            return Ok(None);
        }
        let (mut l, mut h) = self.verify_rows();
        let (l1, h1) = (l.pop().unwrap(), h.pop().unwrap());
        Ok(Some(([l.pop().unwrap(), l1], [h.pop().unwrap(), h1])))
    }

    fn forward_verify2_argmax(
        &mut self,
        tokens: [u32; 2],
        pos0: usize,
        _page_table: &[u32],
    ) -> Result<Option<([u32; 2], [Vec<f32>; 2])>, EngineError> {
        if !self.verify(&tokens, pos0, false)? {
            return Ok(None);
        }
        let mut h = self.verify_rows().1;
        let h1 = h.pop().unwrap();
        Ok(Some(([self.vout.1[0], self.vout.1[1]], [h.pop().unwrap(), h1])))
    }

    fn restore_recurrent(&mut self) -> Result<(), EngineError> {
        self.restore_recurrent_to(0)
    }

    /// State after verified token `k` (0-based): DeltaNet conv/SSM from the snapshots, the PLE history rebuilt from the
    /// chunk's normalized vectors. Nothing to do when `k` is the last verified token.
    fn restore_recurrent_to(&mut self, k: usize) -> Result<(), EngineError> {
        let history = ((self.ple_conv.0 - 1) * self.ple_conv.1) as usize;
        let Some(plan) = graph::rollback(self.vout.1.len(), k, history, self.replay_block.is_some()) else {
            return Ok(());
        };
        let Some(v) = self.ver.as_ref() else {
            return Err(EngineError::Unsupported("no verify state".into()));
        };
        // Replay overwrites speculative KV/index entries at their original positions.
        let replay = self.replay_block.take();
        let slot = plan.slot as u64;
        self.cpu.cpu_drop_last(plan.drop);
        let mut rec = self.ctx.try_begin().map_err(be)?;
        let mut li = 0;
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                let (cs, ss) = (conv_state.size(), ssm_state.size());
                rec.copy_buf_region(&v.snaps[li].0, slot * cs, conv_state, 0, cs);
                rec.copy_buf_region(&v.snaps[li].1, slot * ss, ssm_state, 0, ss);
                li += 1;
            }
        }
        if let Some((pos, tokens)) = replay {
            if self.ple_layer.is_some() {
                rec.copy_buf_region(&v.ple_snap, 0, &self.b.ple_hist, 0, self.b.ple_hist.size());
            }
            rec.finish_and_wait().map_err(be)?;
            return self.run(&tokens[..plan.replay], pos, false);
        }
        if self.ple_layer.is_some() {
            let (n, streams, _, _, _, _) = self.cpu.dims();
            let rb = (n * streams * 4) as u64;
            let b = &self.b;
            let keep = plan.old_rows as u64 * rb;
            if keep > 0 {
                rec.copy_buf_region(&v.ple_snap, plan.old_start as u64 * rb, &b.ple_tmp, 0, keep);
                rec.copy_buf_region(&b.ple_tmp, 0, &b.ple_hist, 0, keep);
            }
            if plan.new_rows > 0 {
                rec.copy_buf_region(&b.ple_nrm, plan.new_start as u64 * rb, &b.ple_hist, keep, plan.new_rows as u64 * rb);
            }
        }
        rec.finish_and_wait().map_err(be)
    }

    fn native_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    fn mtp_draft(&mut self, h: Option<&[f32]>, token: u32, pos: usize) -> Result<u32, EngineError> {
        self.mtp_draft_step(h, token, pos)
    }

    fn mtp_warm(&mut self, hs: &[Vec<f32>], tokens: &[u32], pos0: usize) -> Result<usize, EngineError> {
        self.mtp_warm_rows(hs, tokens, pos0)
    }

    fn max_verify_drafts(&self) -> usize {
        3
    }

    fn reserve_verify_state(&mut self, want_drafts: usize) -> usize {
        // Allocated now, sized for the drafts the engine will use, so a shortage turns speculation off at load
        // instead of pushing buffers out of VRAM at the first verify.
        self.ver_cap = want_drafts.clamp(1, 3);
        if let Err(e) = self.ensure_ver(self.ver_cap) {
            eprintln!("raptor: qwen4exp verify state not allocated ({e}); speculation off");
            self.ver_cap = 0;
        }
        self.ver_cap
    }

    fn mtp_hidden(&self) -> &[f32] {
        &self.h_last
    }

    fn forward_batch_collect_hiddens_tail(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        _page_table: &[u32],
        tail: usize,
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        check_request_control(self.request_control.as_ref(), false)?;
        let total = tokens.len();
        let hw = {
            let (n, streams, _, _, _, _) = self.cpu.dims();
            n * streams
        };
        let from = total.saturating_sub(tail);
        let mut rows: Vec<Vec<f32>> = vec![Vec::new(); total];
        let lent = self.lend_for(total)?;
        let mut at = 0;
        let mut r = Ok(());
        while at < total {
            let end = (at + self.pb).min(total);
            let last = end == total;
            self.collect_from = (end > from).then(|| from.max(at) - at);
            self.want_h = last;
            r = self
                .run(&tokens[at..end], pos0 + at, last)
                .and_then(|()| check_request_control(self.request_control.as_ref(), false));
            let f = self.collect_from.take();
            self.want_h = false;
            if r.is_err() {
                break;
            }
            if let Some(f) = f {
                for (i, row) in self.collected.chunks(hw).enumerate() {
                    rows[at + f + i] = row.to_vec();
                }
            }
            at = end;
        }
        if lent && r.is_err() {
            self.unlend()?;
        }
        r.map(|()| rows)
    }

    fn prefill_chunk_tokens(&self) -> usize {
        self.pb_base
    }

    fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
        self.delta = delta;
        self.cpu.set_delta(delta);
        Ok(())
    }

    fn forward_image_embd(
        &mut self,
        embd: &[f32],
        deepstack: &[&[f32]],
        pos: usize,
        rope: [i32; 3],
        page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        self.forward_image_batch(&[embd], &[deepstack.to_vec()], pos, &[rope], page_table, out)
    }

    fn forward_image_batch(
        &mut self,
        embds: &[&[f32]],
        _deepstack: &[Vec<&[f32]>],
        pos0: usize,
        rope: &[[i32; 3]],
        _page_table: &[u32],
        out: Out,
    ) -> Result<(), EngineError> {
        if embds.len() != rope.len() || embds.is_empty() {
            return Err(EngineError::Unsupported("image batch does not fit this model".into()));
        }
        let hist = self.cpu.image_token();
        let mut at = 0;
        while at < embds.len() {
            let end = (at + self.pb).min(embds.len());
            let inputs: Vec<Inp> = (at..end)
                .map(|i| Inp {
                    emb: embds[i].to_vec(),
                    hist_tok: hist,
                    rope: rope[i],
                })
                .collect();
            self.run_inputs(&inputs, pos0 + at, end == embds.len() && out.logits, None)?;
            at = end;
        }
        Ok(())
    }

    /// Whole-sequence state for prefix reuse: token history, PLE conv history, DeltaNet conv/SSM states.
    fn export_linear_state(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
        let (toks, _) = self.cpu.cpu_snapshot();
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let hl = ((self.ple_conv.0 - 1) * self.ple_conv.1) as usize;
        let mut hist = vec![0f32; if self.ple_layer.is_some() { hl * streams * n } else { 0 }];
        if !hist.is_empty() {
            self.ctx
                .download(&self.b.ple_hist, 0, bytemuck::cast_slice_mut(&mut hist))
                .map_err(be)?;
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(toks.len() as u64).to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&toks));
        out.extend_from_slice(&(hist.len() as u64).to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&hist));
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                for st in [conv_state, ssm_state] {
                    let at = out.len();
                    out.resize(at + st.size() as usize, 0u8);
                    self.ctx.download(st, 0, &mut out[at..]).map_err(be)?;
                }
            }
        }
        Ok(Some(out))
    }

    fn import_linear_state(&mut self, data: &[u8]) -> Result<bool, EngineError> {
        self.pending_mtp_warm.clear();
        let rd = |at: usize| u64::from_le_bytes(data[at..at + 8].try_into().unwrap()) as usize;
        if data.len() < 16 {
            return Ok(false);
        }
        let n_toks = rd(0);
        let mut at = 8;
        if n_toks > self.max_ctx || data.len() < at + n_toks * 4 + 8 {
            return Ok(false);
        }
        let toks: Vec<u32> = data[at..at + n_toks * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        at += n_toks * 4;
        let n_hist = rd(at);
        at += 8;
        let (n, streams, _, _, _, _) = self.cpu.dims();
        let hl = ((self.ple_conv.0 - 1) * self.ple_conv.1) as usize;
        let expected_hist = if self.ple_layer.is_some() { hl * streams * n } else { 0 };
        if n_hist != expected_hist || data.len() < at + n_hist * 4 || toks.iter().any(|&tok| tok as usize >= self.n_vocab) {
            return Ok(false);
        }
        let hist: Vec<f32> = data[at..at + n_hist * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        at += n_hist * 4;
        // Check the device-state size before touching anything.
        let need: usize = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                GMixer::Linear { conv_state, ssm_state, .. } => (conv_state.size() + ssm_state.size()) as usize,
                _ => 0,
            })
            .sum();
        if data.len() != at + need {
            return Ok(false);
        }
        for l in &self.layers {
            if let GMixer::Linear { conv_state, ssm_state, .. } = &l.mixer {
                for st in [conv_state, ssm_state] {
                    let sz = st.size() as usize;
                    self.ctx.upload(st, 0, &data[at..at + sz]).map_err(be)?;
                    at += sz;
                }
            }
        }
        if !hist.is_empty() {
            self.ctx.upload(&self.b.ple_hist, 0, bytemuck::cast_slice(&hist)).map_err(be)?;
        }
        self.cpu.cpu_restore(toks, &[]);
        Ok(true)
    }

    fn save_disk_prefix(&mut self, revision: &str, tokens: &[u32], state: &[u8]) -> Result<(), EngineError> {
        let Some(dir) = std::env::var_os("RAPTOR_QWEN4_SNAPSHOT_DIR").filter(|dir| !dir.is_empty()) else {
            return Ok(());
        };
        if tokens.len() < snapshot::MIN_TOKENS || tokens.len() > self.cap {
            return Ok(());
        }
        let regions = self.disk_cache_regions(tokens.len());
        if regions.iter().any(|(buffer, size)| *size as u64 > buffer.size()) {
            return Ok(());
        }
        let cache_bytes = regions.iter().map(|(_, size)| size).sum();
        let Some(mut bytes) = snapshot::start(&snapshot::key(revision), tokens, state, cache_bytes) else {
            return Ok(());
        };
        for (buffer, size) in regions {
            check_request_control(self.request_control.as_ref(), false)?;
            let start = bytes.len();
            bytes.resize(start + size, 0);
            self.ctx.download(buffer, 0, &mut bytes[start..]).map_err(be)?;
        }
        snapshot::write(std::path::Path::new(&dir), &mut bytes, self.request_control.as_ref())
            .map_err(|err| EngineError::Backend(err.to_string()))
    }

    fn restore_disk_prefix(&mut self, revision: &str, prompt: &[u32]) -> Result<Option<(usize, Vec<u8>)>, EngineError> {
        let Some(dir) = std::env::var_os("RAPTOR_QWEN4_SNAPSHOT_DIR").filter(|dir| !dir.is_empty()) else {
            return Ok(None);
        };
        if prompt.len() <= snapshot::MIN_TOKENS {
            return Ok(None);
        }
        let key = snapshot::key(revision);
        let Some(bytes) = snapshot::read(std::path::Path::new(&dir), &key, prompt, self.request_control.as_ref())
            .map_err(|err| EngineError::Backend(err.to_string()))?
        else {
            return Ok(None);
        };
        let Some(restored) = snapshot::decode(&bytes, &key, prompt) else {
            return Ok(None);
        };
        let history_size = restored.tokens * 4;
        let saved_len = (restored.tokens as u64).to_le_bytes();
        let expected: &[u8] = bytemuck::cast_slice(&prompt[..restored.tokens]);
        if restored.state.get(..8) != Some(saved_len.as_slice()) || restored.state.get(8..8 + history_size) != Some(expected) {
            return Ok(None);
        }
        self.ensure_cap(restored.tokens + 1)?;
        let regions = self.disk_cache_regions(restored.tokens);
        if regions.iter().any(|(buffer, size)| *size as u64 > buffer.size())
            || regions.iter().map(|(_, size)| size).sum::<usize>() != restored.cache.len()
        {
            return Ok(None);
        }
        let mut cache = restored.cache;
        for (buffer, size) in regions {
            check_request_control(self.request_control.as_ref(), false)?;
            let (data, rest) = cache.split_at(size);
            self.ctx.upload(buffer, 0, data).map_err(be)?;
            cache = rest;
        }
        if self.import_linear_state(restored.state)? {
            Ok(Some((restored.tokens, restored.state.to_vec())))
        } else {
            Ok(None)
        }
    }

    fn logits(&self) -> &[f32] {
        &self.logits[..self.n_vocab]
    }

    fn hidden(&self) -> &[f32] {
        &self.hidden
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::{Executor, Out};

    #[test]
    fn idle_grace_defaults_and_zero_override() {
        assert_eq!(idle_grace_ms(None), 30_000);
        assert_eq!(idle_grace_ms(Some("invalid")), 30_000);
        assert_eq!(idle_grace_ms(Some(" 0 ")), 0);
        assert_eq!(idle_grace_ms(Some("1500")), 1500);
    }

    fn model() -> Option<Arc<GgufFile>> {
        let p = std::env::var("RAPTOR_QWEN4_TEST_MODEL").ok()?;
        Some(Arc::new(GgufFile::open(p).ok()?))
    }

    fn argmax(l: &[f32]) -> usize {
        (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap()
    }

    /// Largest difference over the 16 highest logits of `b` (the full-vocabulary maximum is dominated by noise on
    /// tokens that never matter).
    fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
        let mut idx: Vec<usize> = (0..b.len()).collect();
        idx.sort_by(|&x, &y| b[y].total_cmp(&b[x]));
        idx[..16].iter().map(|&i| (a[i] - b[i]).abs()).fold(0.0, f32::max)
    }

    #[test]
    #[ignore = "requires RAPTOR_QWEN4_TEST_MODEL and an exclusive Vulkan GPU"]
    fn greedy_readback_matches_logits_and_state() {
        let mut ex = Qwen4VkExec::new(model().expect("Qwen4 test model"), 2048).unwrap();
        let out = Out {
            logits: true,
            hidden: false,
        };
        let prompt = [760, 6511, 314, 9338, 369, 11751, 13, 561];
        let mut reference = Vec::new();
        ex.reset_recurrent().unwrap();
        for (pos, &token) in prompt.iter().enumerate() {
            ex.forward(token, pos, &[], out).unwrap();
            reference.push(argmax(ex.logits()) as u32);
        }
        let last = ex.logits().to_vec();
        ex.reset_recurrent().unwrap();
        for (pos, &token) in prompt[..prompt.len() - 1].iter().enumerate() {
            assert_eq!(ex.forward_argmax(token, pos, &[]).unwrap(), Some(reference[pos]));
        }
        ex.forward(*prompt.last().unwrap(), prompt.len() - 1, &[], out).unwrap();
        assert!(ex.logits() == last);
    }

    /// Verify chunks reproduce sequential single-token decoding, and restoring to a rollback point leaves the state a
    /// sequential run would have (needs RAPTOR_QWEN4_TEST_MODEL, a GPU and several GiB).
    #[test]
    #[ignore = "needs a Qwen4 GGUF"]
    fn verify_matches_sequential_and_rolls_back() {
        let Some(g) = model() else { return };
        let mut ex = Qwen4VkExec::new(g, 2048).unwrap();
        let prompt: Vec<u32> = vec![
            760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314,
        ];
        let chunk: [u32; 3] = [9564, 13, 561];
        let alt: u32 = 11751;
        let out = Out {
            logits: true,
            hidden: false,
        };
        let n = prompt.len();
        let pt: Vec<u32> = Vec::new();

        // Reference: sequential.
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        let mut seq = Vec::new();
        for (i, &t) in chunk.iter().enumerate() {
            ex.forward(t, n + i, &pt, out).unwrap();
            seq.push(ex.logits().to_vec());
        }
        // Reference for the rollback case: after chunk[0], chunk[1], then `alt`.
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        ex.forward_batch(&chunk[..2], n, &pt, out).unwrap();
        ex.forward(alt, n + 2, &pt, out).unwrap();
        let seq_alt = ex.logits().to_vec();

        // Plain batched forward of the same chunk (the prefill path): the noise floor of batching.
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        ex.forward_batch(&chunk, n, &pt, out).unwrap();
        eprintln!("plain batch vs sequential, last row: {:.4}", maxdiff(ex.logits(), &seq[2]));
        let ex_batch_last = ex.logits().to_vec();

        // Verify chunk.
        ex.reset_recurrent().unwrap();
        ex.forward_batch(&prompt, 0, &pt, out).unwrap();
        let (ls, _hs) = ex.forward_verify_logits(&chunk, n, &pt).unwrap().expect("verify supported");
        // The last row is exactly the plain batched forward; earlier rows differ from it only by batch-width noise.
        for i in 0..3 {
            let d = maxdiff(&ls[i], &seq[i]);
            eprintln!("row {i}: max |diff| {d:.4}, argmax {} vs {}", argmax(&ls[i]), argmax(&seq[i]));
        }
        for i in 0..3 {
            assert_eq!(ex.vout.1[i] as usize, argmax(&ls[i]), "device argmax of row {i}");
        }
        assert!(
            maxdiff(&ls[2], ex_batch_last.as_slice()) < 1e-3,
            "verify differs from the plain batch"
        );
        // Roll back to the state after chunk[1], then continue with `alt`.
        ex.restore_recurrent_to(1).unwrap();
        ex.forward(alt, n + 2, &pt, out).unwrap();
        let d = maxdiff(ex.logits(), &seq_alt);
        eprintln!("after rollback: max |diff| {d:.4}");
        assert!(d < 0.5, "rollback state diverges: {d}");
    }

    #[test]
    #[ignore = "needs RAPTOR_QWEN4_TEST_MODEL, RAPTOR_LOOKUP_BLOCK=256 and a GPU"]
    fn block_rejection_restores_prefix() {
        let mut ex = Qwen4VkExec::new(model().expect("Qwen4 GGUF"), 2048).unwrap();
        let width = ex.lookup_block_rows();
        assert!(width >= 64);
        let tokens: Vec<u32> = (1000..).take(width + 17).collect();
        let out = Out {
            logits: true,
            hidden: false,
        };
        for keep in [1, width / 2, width - 1] {
            ex.reset_recurrent().unwrap();
            ex.forward_batch(&tokens[..17], 0, &[], out).unwrap();
            ex.forward_batch(&tokens[17..17 + keep], 17, &[], out).unwrap();
            ex.forward(561, 17 + keep, &[], out).unwrap();
            let reference = ex.logits().to_vec();
            ex.reset_recurrent().unwrap();
            ex.forward_batch(&tokens[..17], 0, &[], out).unwrap();
            let (ids, _) = ex.forward_verify_argmax(&tokens[17..], 17, &[]).unwrap().unwrap();
            assert_eq!(ids.len(), width);
            ex.restore_recurrent_to(keep - 1).unwrap();
            ex.forward(561, 17 + keep, &[], out).unwrap();
            let diff = maxdiff(ex.logits(), &reference);
            eprintln!("after keeping {keep} rows, max top-16 logit difference {diff}");
            assert!(diff < 1e-3);
        }
    }

    /// Multi-slot decode reproduces solo decode: four sequences prefilled into slots, then stepped together with
    /// teacher-forced tokens, plus single-slot load/forward/save steps. Bit-identical while every routed-expert layer
    /// runs on the GPU (CPU-placed layers batch the rows and differ by rounding).
    #[test]
    #[ignore = "needs a Qwen4 GGUF"]
    fn multi_slot_matches_solo() {
        let Some(g) = model() else { return };
        let mut ex = Qwen4VkExec::new(g, 4096).unwrap();
        // Keep chunk sizes identical between solo and slot prefills (slot_mode disables pb_lend).
        ex.pb_lend = 0;
        let out = Out {
            logits: true,
            hidden: false,
        };
        let pt: Vec<u32> = Vec::new();
        let mk = |n: usize, seed: u32| -> Vec<u32> { (0..n as u32).map(|i| 1000 + (i * 7919 + seed * 104729) % 60000).collect() };
        // The 2036-token one crosses its slot's first capacity (2048) while decoding; the 2300-token one decodes with
        // sparse attention.
        let prompts = [mk(40, 1), mk(2300, 2), mk(17, 3), mk(2036, 4)];
        let steps = 8;
        let teach = |p: usize, t: usize| 3000 + (p as u32 * 977 + t as u32 * 131) % 30000;
        // Solo reference.
        let mut solo: Vec<Vec<Vec<f32>>> = Vec::new();
        for (pi, p) in prompts.iter().enumerate() {
            ex.reset_recurrent().unwrap();
            ex.forward_batch(p, 0, &pt, out).unwrap();
            let mut ls = vec![ex.logits().to_vec()];
            for t in 0..steps {
                ex.forward(teach(pi, t), p.len() + t, &pt, out).unwrap();
                ls.push(ex.logits().to_vec());
            }
            solo.push(ls);
        }
        // Slots: prefill each through the working state, as the engine does.
        for (pi, p) in prompts.iter().enumerate() {
            assert!(ex.slot_state_alloc(pi).unwrap());
            ex.reset_recurrent().unwrap();
            ex.forward_batch(p, 0, &pt, out).unwrap();
            let d = maxdiff(ex.logits(), &solo[pi][0]);
            eprintln!("slot {pi} prefill: max |diff| {d:.4}");
            assert!(d < 1e-3, "prefill differs");
            ex.slot_state_save(pi).unwrap();
        }
        let mut worst = 0f32;
        for t in 0..steps {
            if t == 3 {
                // One single-slot step per sequence through load / forward / save.
                for (pi, p) in prompts.iter().enumerate() {
                    ex.slot_state_load(pi).unwrap();
                    ex.forward(teach(pi, t), p.len() + t, &pt, out).unwrap();
                    ex.slot_state_save(pi).unwrap();
                    let d = maxdiff(ex.logits(), &solo[pi][t + 1]);
                    eprintln!("t={t} slot {pi} (single): max |diff| {d:.4}");
                    assert!(d < 1e-3, "single-slot step differs");
                }
                continue;
            }
            let st: Vec<SlotStep<'_>> = prompts
                .iter()
                .enumerate()
                .map(|(pi, p)| SlotStep {
                    token: teach(pi, t),
                    pos: p.len() + t,
                    page_table: &pt,
                    rec_slot: pi,
                    rope_delta: 0,
                    swa_lease: 0,
                })
                .collect();
            let ls = ex.forward_multi_slot(&st).unwrap().expect("multi-slot supported");
            for (pi, l) in ls.iter().enumerate() {
                let d = maxdiff(l, &solo[pi][t + 1]);
                worst = worst.max(d);
                eprintln!(
                    "t={t} slot {pi}: max |diff| {d:.4}, argmax {} vs {}",
                    argmax(l),
                    argmax(&solo[pi][t + 1])
                );
                assert_eq!(argmax(l), argmax(&solo[pi][t + 1]), "argmax differs at t={t} slot {pi}");
            }
        }
        assert!(worst < 0.5, "multi-slot logits diverge: {worst}");
    }

    /// Decode throughput of 1, 2, 4 and 8 sequences stepped together through `forward_multi_slot`.
    #[test]
    #[ignore = "needs a Qwen4 GGUF"]
    fn multi_slot_throughput() {
        let Some(g) = model() else { return };
        let mut ex = Qwen4VkExec::new(g, 4096).unwrap();
        let out = Out {
            logits: true,
            hidden: false,
        };
        let pt: Vec<u32> = Vec::new();
        let n0 = 300;
        for id in 0..8 {
            let p: Vec<u32> = (0..n0 as u32).map(|i| 1000 + (i * 7919 + id * 104729) % 60000).collect();
            assert!(ex.slot_state_alloc(id as usize).unwrap());
            ex.reset_recurrent().unwrap();
            ex.forward_batch(&p, 0, &pt, out).unwrap();
            ex.slot_state_save(id as usize).unwrap();
        }
        let set = ex.slots[1].as_ref().unwrap();
        let bytes: u64 = set
            .full
            .iter()
            .map(|(kv, ix)| kv.size() + ix.as_ref().map_or(0, |(r, p)| r.size() + p.size()))
            .sum::<u64>()
            + set.lin.iter().map(|(c, s)| c.size() + s.size()).sum::<u64>()
            + set.pos3_all.size()
            + set.ple_hist.size();
        eprintln!("slot state at {} tokens: {} MiB", set.cap, bytes >> 20);
        // Every step rewrites position `n0` (the timing only needs the work, not a coherent sequence).
        for n in [1usize, 2, 4, 8, 1, 2, 4, 8] {
            let reps = 30;
            let t0 = std::time::Instant::now();
            for r in 0..reps {
                let st: Vec<SlotStep<'_>> = (0..n)
                    .map(|i| SlotStep {
                        token: 2000 + (r as u32 * 31 + i as u32 * 977) % 40000,
                        pos: n0,
                        page_table: &pt,
                        rec_slot: i,
                        rope_delta: 0,
                        swa_lease: 0,
                    })
                    .collect();
                ex.forward_multi_slot(&st).unwrap().unwrap();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
            eprintln!("slots={n}: {ms:.2} ms/step, {:.1} tok/s aggregate", n as f64 * 1e3 / ms);
        }
    }

    /// Acceptance of the MTP head on plain prose (needs RAPTOR_QWEN4_TEST_MODEL with a sibling mtp-*.gguf).
    #[test]
    #[ignore = "needs a Qwen4 GGUF and its MTP file"]
    fn mtp_draft_acceptance() {
        let Some(g) = model() else { return };
        let mut ex = Qwen4VkExec::new(g, 2048).unwrap();
        assert!(ex.native_mtp(), "no MTP head attached");
        let prompt: Vec<u32> = vec![
            623, 279, 3988, 6353, 279, 2235, 7397, 4600, 14428, 1441, 310, 279, 54517, 11, 1332, 780, 2526, 14882, 28260, 364, 1384, 13,
            1216, 12689, 1086, 279, 61789, 11, 14943, 974, 494, 279, 26655, 11, 321, 14936, 279, 6797, 9704, 888, 279, 11012, 2919, 1345,
            500, 346, 68042, 4086, 806, 3294, 13,
        ];
        let n = prompt.len();
        let pt: Vec<u32> = Vec::new();
        ex.reset_recurrent().unwrap();
        let rows = ex.forward_batch_collect_hiddens_tail(&prompt, 0, &pt, 256).unwrap();
        assert_eq!(rows.len(), n);
        assert_eq!(ex.mtp_warm(&rows[..n - 1], &prompt[1..], 0).unwrap(), n - 1);
        let mut h = ex.mtp_hidden().to_vec();
        assert_eq!(h.len(), rows[n - 1].len());
        let mut tok = argmax(ex.logits()) as u32;
        let (mut hit, mut total) = (0, 0);
        let mut text = vec![tok];
        for step in 0..60 {
            let pos = n + step; // position of `tok`
            let d = ex.mtp_draft(Some(&h), tok, pos - 1).unwrap();
            ex.forward(
                tok,
                pos,
                &pt,
                Out {
                    logits: true,
                    hidden: true,
                },
            )
            .unwrap();
            let next = argmax(ex.logits()) as u32;
            h = ex.mtp_hidden().to_vec();
            total += 1;
            hit += usize::from(d == next);
            tok = next;
            text.push(tok);
        }
        eprintln!("MTP draft acceptance: {hit}/{total}; tokens {text:?}");
        assert!(hit * 10 >= total * 3, "acceptance {hit}/{total} is implausibly low");
    }
}
