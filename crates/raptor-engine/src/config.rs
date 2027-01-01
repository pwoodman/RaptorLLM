mod geometry;
use crate::arch::{arch_spec, supported_arch_list, ArchSpec, AttnGateStyle, LayerLayout, MoeStyle};
use crate::canvas::{scalar, CanvasConfig};
use crate::exec::EngineError;
use geometry::{ModelGrid, ModelStep};
use raptor_gguf::GgufFile;
use std::collections::{HashMap, HashSet};

/// PrismML online blockwise Walsh-Hadamard rotation metadata (`prism.hadamard.*`).
#[derive(Debug, Clone)]
pub struct PrismHadamardConfig {
    pub block_size: usize,
    /// Input width -> explicit `+1.0 / -1.0` sign vector (empty when `sign_mode == "identity"`).
    pub signs: HashMap<usize, Vec<f32>>,
    /// Weight tensor names whose inputs must be forward-rotated: `H * (signs * x)`.
    pub weight_names: HashSet<String>,
    /// Embedding tensor names whose looked-up rows must be inverse-rotated: `signs * (H * z)`.
    pub inverse_weight_names: HashSet<String>,
    /// When true, `*.ssm_out.weight` expects value heads permuted tiled `[rep, nk, hd]` -> grouped `[nk, rep, hd]`.
    pub gdn_v_grouped: bool,
}

impl PrismHadamardConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Option<Self>, EngineError> {
        let Some(ver) = g.get_u64("prism.hadamard.version") else {
            return Ok(None);
        };
        if ver != 1 && ver != 2 {
            return Err(EngineError::Unsupported(format!("prism.hadamard.version={ver}")));
        }
        let block_size = g.get_u64("prism.hadamard.block_size").unwrap_or(0) as usize;
        if block_size == 0 || !block_size.is_power_of_two() || block_size > 1024 {
            return Err(EngineError::Unsupported(format!("prism.hadamard.block_size={block_size}")));
        }
        let transform = g.get_str("prism.hadamard.transform").unwrap_or("");
        if transform != "normalized-sylvester-walsh-hadamard" {
            return Err(EngineError::Unsupported(format!("prism.hadamard.transform={transform}")));
        }
        let axis = g.get_str("prism.hadamard.axis").unwrap_or("");
        if axis != "input-last-dimension" {
            return Err(EngineError::Unsupported(format!("prism.hadamard.axis={axis}")));
        }
        let sign_mode = g.get_str("prism.hadamard.sign_mode").unwrap_or("identity");
        let mut signs = HashMap::new();
        if sign_mode == "explicit" {
            let widths = g
                .ints("prism.hadamard.sign_widths")
                .ok_or_else(|| EngineError::Unsupported("missing prism.hadamard.sign_widths".into()))?;
            let values = g
                .ints("prism.hadamard.sign_values")
                .ok_or_else(|| EngineError::Unsupported("missing prism.hadamard.sign_values".into()))?;
            let mut off = 0usize;
            for &w in widths {
                let w = w as usize;
                if off + w > values.len() {
                    return Err(EngineError::Unsupported("prism.hadamard.sign_values truncated".into()));
                }
                let vec: Vec<f32> = values[off..off + w].iter().map(|&v| if v < 0 { -1.0 } else { 1.0 }).collect();
                signs.insert(w, vec);
                off += w;
            }
        } else if sign_mode != "identity" {
            return Err(EngineError::Unsupported(format!("prism.hadamard.sign_mode={sign_mode}")));
        }
        let weight_names: HashSet<String> = g
            .strings("prism.hadamard.weight_names")
            .map(|v| v.iter().cloned().collect())
            .unwrap_or_default();
        let inverse_weight_names: HashSet<String> = g
            .strings("prism.hadamard.inverse_weight_names")
            .map(|v| v.iter().cloned().collect())
            .unwrap_or_default();
        let gdn_v_grouped = g.get_bool("prism.hadamard.gdn_v_grouped").unwrap_or(false);
        Ok(Some(Self {
            block_size,
            signs,
            weight_names,
            inverse_weight_names,
            gdn_v_grouped,
        }))
    }

    pub fn needs_forward(&self, tensor_name: &str) -> bool {
        self.weight_names.contains(tensor_name)
    }

    pub fn needs_inverse(&self, tensor_name: &str) -> bool {
        self.inverse_weight_names.contains(tensor_name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LayerKind {
    FullAttn {
        n_head_kv: usize,
        /// Per-layer attention geometry (Gemma 4 mixes 256- and 512-wide heads); equal to the model-wide values elsewhere.
        head_dim: usize,
        n_head: usize,
        n_rot: usize,
        /// False for layers that read the KV cache of an earlier layer (`kv_layer_idx` then names the source).
        writes_kv: bool,
        gated_q: bool,
        qk_norm: bool,
        /// Index among attention layers (for compact KV buffer allocation).
        kv_layer_idx: usize,
        sliding_window: usize,
        rope_base: f32,
        use_rope_factors: bool,
        head_gate: bool,
        /// Elementwise output gate (`blk.{i}.attn_gate.weight` of shape `[n_embd, n_head * head_dim]`, MiniCPM5 MoE).
        attn_gate: bool,
    },
    ShortConv {
        l_cache: usize,
    },
    DeltaNet {
        n_k_heads: usize,
        n_v_heads: usize,
        state_dim: usize,
        k_conv: usize,
    },
}

/// Mixture-of-experts FFN of the generic executors (Qwen3-MoE, Gemma 4 MoE, MiniCPM5 MoE).
#[derive(Debug, Clone, Copy)]
pub struct MoeConfig {
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    /// Multiplier on the (renormalized) routing weights; 1.0 for Qwen3-MoE.
    pub scale: f32,
    /// Gemma 4: a dense gated-GELU MLP runs next to the experts (its own norms), gate and up come as one fused
    /// `ffn_gate_up_exps` tensor, the router sees a scaled norm of the residual and the expert outputs carry a
    /// per-expert scale. False for Qwen3-MoE, where `ffn_gate` / `ffn_up` / `ffn_down` of a layer are the experts.
    pub gemma4: bool,
    /// Sigmoid router with optional `exp_probs_b.bias` (MiniCPM5 MoE) instead of softmax (Qwen3-MoE / Gemma 4).
    pub sigmoid: bool,
    /// Renormalize the selected experts' routing weights to sum 1 before multiplying by `scale`.
    pub norm_weights: bool,
    /// Number of leading dense FFN layers (`blk.0..leading_dense`) before routed-expert layers begin.
    pub leading_dense: usize,
    /// Width of the shared expert FFN (`ffn_{gate,up,down}_shexp.weight`); 0 when absent.
    pub n_ff_shexp: usize,
    /// Sigmoid router: the selection bias is added to the raw logit (`bienenelfe1`), not to the probability.
    pub bias_on_logit: bool,
}

impl MoeConfig {
    /// Activation width the FFN scratch buffers must hold per token.
    pub fn scratch_ff(&self, n_ff: usize) -> usize {
        n_ff.max(self.n_ff_shexp)
            .max(self.n_used * self.n_ff_exp * if self.gemma4 { 2 } else { 1 })
    }
}

/// How a model with masked-diffusion training drafts (`ModelConfig::mask_drafts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskDrafts {
    pub mask_token: u32,
    /// Tokens of a block it was trained on, the known first one included.
    pub block: usize,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub n_layer: usize,
    /// Number of distinct physical layer blocks in the GGUF (equals `n_layer` except for looped transformers like `nanbeige`).
    pub n_layer_phys: usize,
    /// The `blk.N` whose tensors each layer uses: its own except for the later visits of looped layers.
    pub layer_src: Vec<usize>,
    /// SenseNova Loop's two residual streams.
    pub mhc: Option<TwoStreams>,
    /// Nanbeige looped transformer: skip the inter-loop `output_norm` between loop passes when true.
    pub skip_loop_final_norm: bool,
    pub n_kv_layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub n_ctx_train: usize,
    pub n_vocab: usize,
    /// 0 = adjacent pairs (llama), 1 = split halves (neox, qwen2, lfm2, qwen35)
    pub rope_mode: u32,
    pub qkv_bias: bool,
    pub tied_output: bool,
    pub output_norm_name: String,
    pub ffn_norm_suffix: String,
    pub layer_kinds: Vec<LayerKind>,
    pub is_hybrid: bool,
    pub has_post_norms: bool,
    pub hadamard: Option<PrismHadamardConfig>,
    /// Qwen3-VL: number of decoder layers whose output receives a DeepStack image feature (0 otherwise).
    pub n_deepstack: usize,
    /// Qwen3-VL interleaved M-RoPE section sizes (`rope.dimension_sections`); `None` for plain RoPE models.
    pub rope_sections: Option<[usize; 4]>,
    /// Routed-experts FFN in every layer (`n_ff` is then `n_used * n_ff_exp`, the per-token activation width).
    pub moe: Option<MoeConfig>,
    /// Width of the per-layer input embeddings (Gemma 4 E-models), 0 when absent.
    pub per_layer_dim: usize,
    /// `tanh(x / c) * c` on the logits (Gemma); 0 = off.
    pub logit_softcap: f32,
    /// Attention score scale when it is not `1/sqrt(head_dim)` (Gemma 4: 1.0). Executors fold the ratio into the
    /// query-norm weights at load, so the attention kernels keep their fixed `1/sqrt(head_dim)`.
    pub attn_scale: Option<f32>,
    /// Gemma 2 attention-logit soft-cap (`cap * tanh(score / cap)`); 0 disables it.
    pub attn_softcap: f32,
    /// False for OLMo 2, whose attention and FFN read the un-normalised residual stream.
    pub pre_norms: bool,
    /// cos/sin magnitude scale of RoPE (Phi-3 LongRoPE attention factor or YaRN mscale); 1.0 elsewhere.
    pub rope_mscale: f32,
    /// Per-frequency divisors synthesized for YaRN RoPE scaling (`rope.scaling.type == "yarn"`).
    pub rope_yarn_factors: Option<Vec<f32>>,
    /// Queries grow with the position, Ministral 3: times `1 + scale * ln(1 + floor(pos / period))` as `(scale, period)`.
    pub attn_temp: Option<(f32, usize)>,
    /// Set for a causal model that can also fill in a block of mask tokens (Nemotron-Labs-Diffusion): it drafts for itself.
    pub mask_drafts: Option<MaskDrafts>,
    /// Set for a model that writes a block of tokens at once (DiffusionGemma).
    pub canvas: Option<CanvasConfig>,
    /// Per-layer output multiplier (`layer_output_scale`, Gemma 4); empty when absent.
    pub layer_out_scale: Vec<f32>,
    /// Gated GELU (tanh) instead of SwiGLU in the FFN (Gemma).
    pub act_gelu: bool,
    /// With `act_gelu`: the exact (erf) GELU instead of the tanh form (Spark X2.5).
    pub gelu_erf: bool,
    /// Input embeddings are multiplied by this (Gemma: sqrt(n_embd)); 1.0 elsewhere. Not applied to the tied head.
    pub embd_scale: f32,
    /// Unweighted RMS norm (eps `eps`) on the input embeddings, after `embd_scale` (Muse Glimmer).
    pub embd_norm: bool,
    /// Epsilon of the post-attention / post-FFN norms (`eps` unless the architecture says otherwise).
    pub post_eps: f32,
    /// Multiplier on the logits before the soft-cap (Muse Glimmer `logit_scale`); executors fold it into the final
    /// norm weight. 1.0 elsewhere.
    pub logit_scale: f32,
    /// Linear RoPE scaling divisor of the global-attention layers (Gemma 3 4B and up: 8); 1.0 when absent.
    /// Applied through a synthesized `rope_freqs` factor vector.
    pub rope_linear_factor: f32,
}

/// Architectures (GGUF `general.architecture`) the native engine runs; everything else goes to the bridge.
pub fn is_native_arch(arch: &str) -> bool {
    arch_spec(arch).is_some()
}

/// SenseNova Loop: in the layers `start..end` (`blk` numbers) the residual stream is two streams `a`, `b`. Before the
/// attention and before the FFN a router reads both and gives the block's input `a * i0 + b * i1`; afterwards
/// `[a, b] = mix * [a, b] + [p0, p1] * out`, where the 2x2 `mix` is made doubly stochastic by `iterations` Sinkhorn
/// steps. Both streams start as copies of the single one and end as their mean.
#[derive(Debug, Clone, PartialEq)]
pub struct TwoStreams {
    pub start: usize,
    pub end: usize,
    pub iterations: u32,
    pub pre_scale: f32,
    pub fixed_identity: bool,
}

impl TwoStreams {
    /// The tensor block of every layer, and the stream settings.
    fn from_gguf(g: &GgufFile, arch: &str, n_layer: usize) -> Result<(Vec<usize>, Self), EngineError> {
        let req = |s: &str| {
            g.arch_u64(s)
                .map(|v| v as usize)
                .ok_or_else(|| EngineError::Unsupported(format!("missing {arch}.{s}")))
        };
        let (l0, l1, count) = (req("loop.start")?, req("loop.end")?, req("loop.count")?);
        let (start, end) = (req("hyper_connection.start")?, req("hyper_connection.end")?);
        let iterations = req("hyper_connection.sinkhorn_iterations")?;
        let pre_scale = g.arch_f64("hyper_connection.pre_scale").unwrap_or(1.0) as f32;
        let extra = l1.checked_sub(l0).and_then(|w| w.checked_mul(count.checked_sub(1)?));
        let ok = l0 < l1
            && l1 <= n_layer
            && extra.is_some_and(|e| e <= n_layer - l1)
            && l0 <= start
            && 0 < start
            && start < end
            && end <= l1
            && req("hyper_connection.count")? == 2
            && (1..=20).contains(&iterations)
            && pre_scale.is_finite()
            && pre_scale > 0.0;
        if !ok {
            return Err(EngineError::Unsupported(format!("{arch} loop or hyper-connection layout")));
        }
        let src: Vec<usize> = (0..n_layer)
            .map(|i| {
                if (l0..l0 + (l1 - l0) * count).contains(&i) {
                    l0 + (i - l0) % (l1 - l0)
                } else {
                    i
                }
            })
            .collect();
        // The mean of the streams is taken where another layer follows.
        if src.last().is_none_or(|l| (start..end).contains(l)) {
            return Err(EngineError::Unsupported(format!("{arch}: two streams in the last layer")));
        }
        let streams = Self {
            start,
            end,
            iterations: iterations as u32,
            pre_scale,
            fixed_identity: g.get_bool(&format!("{arch}.hyper_connection.fixed_identity")).unwrap_or(false),
        };
        Ok((src, streams))
    }
}

fn attn_temp(g: &GgufFile, arch: &str) -> Option<(f32, usize)> {
    let scale = match arch {
        "mistral3" => g.arch_f64("attention.temperature_scale")? as f32,
        "dream" => 0.1, // left out by the converter
        _ => return None,
    };
    let period = g.arch_u64("rope.scaling.original_context_length")? as usize;
    (scale != 0.0 && period > 0).then_some((scale, period))
}

/// Only models whose outputs name the token at their own position while masked (`shift_logits` = false).
fn mask_drafts(g: &GgufFile) -> Option<MaskDrafts> {
    let mask_token = g.get_u64("tokenizer.ggml.mask_token_id")? as u32;
    let (block, shifted) = if g.architecture() == Some("dream") {
        (32, g.get_bool("diffusion.shift_logits").unwrap_or(true))
    } else {
        let shifted = g.get_bool("nemotron_labs.diffusion.shift_logits").unwrap_or(false);
        (g.get_u64("nemotron_labs.diffusion.block_length")? as usize, shifted)
    };
    let known = g.tensor("token_embd.weight").is_some_and(|t| (mask_token as usize) < t.n_rows());
    (!shifted && known && (2..=256).contains(&block)).then_some(MaskDrafts { mask_token, block })
}

impl ModelConfig {
    /// What the query of the token at `pos` is multiplied by (`attn_temp`), 1 for almost every model and position.
    pub fn query_scale(&self, pos: usize) -> f32 {
        match self.attn_temp {
            Some((scale, period)) => 1.0 + scale * ((1 + pos / period) as f32).ln(),
            None => 1.0,
        }
    }

    /// Static architecture specification from `arch::ARCH_SPECS`.
    #[inline]
    pub fn spec(&self) -> &'static ArchSpec {
        arch_spec(&self.arch).expect("ModelConfig constructed for known native arch")
    }
    /// Whether layer `il` works on two residual streams, and whether they start there (see `TwoStreams`).
    pub fn two_streams(&self, il: usize) -> Option<(&TwoStreams, bool)> {
        let (m, src) = (self.mhc.as_ref()?, *self.layer_src.get(il)?);
        (m.start..m.end).contains(&src).then_some((m, src == m.start))
    }
    /// Whether an inter-loop RMSNorm with `output_norm` runs after logical layer `il` (`nanbeige`).
    #[inline]
    pub fn loop_norm_after(&self, il: usize) -> bool {
        self.n_layer_phys < self.n_layer
            && !self.skip_loop_final_norm
            && (il + 1).is_multiple_of(self.n_layer_phys)
            && il + 1 < self.n_layer
    }
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Image tokens of this decoder take plain RoPE positions (one per token) instead of Qwen-VL's
    /// multimodal (t, h, w) ids: the Gemma families.
    pub fn image_linear_positions(&self) -> bool {
        self.spec().image_linear_positions
    }

    /// The tokens of one image attend to each other in both directions (llama.cpp `mtmd_decode_use_non_causal`):
    /// Gemma 3, and Gemma 4 except E2B / E4B (widths 1536 / 2560), which keep causal attention.
    pub fn image_bidirectional(&self) -> bool {
        self.arch == "gemma3" || (self.arch == "gemma4" && !matches!(self.n_embd, 1536 | 2560))
    }

    /// `(n_head_kv, head_dim)` of every KV-writing attention layer, indexed by `kv_layer_idx`. Gemma 4 mixes
    /// 8 x 256 sliding-window layers with 1 x 512 global ones; every other model has one geometry throughout.
    pub fn kv_layer_dims(&self) -> Vec<(usize, usize)> {
        let mut dims = vec![(self.n_head_kv, self.head_dim); self.n_kv_layers];
        for k in &self.layer_kinds {
            if let LayerKind::FullAttn {
                writes_kv: true,
                kv_layer_idx,
                n_head_kv,
                head_dim,
                ..
            } = k
            {
                if let Some(d) = dims.get_mut(*kv_layer_idx) {
                    *d = (*n_head_kv, *head_dim);
                }
            }
        }
        dims
    }

    /// RoPE factor table for executors: per-frequency divisors (`rope_freqs.weight`, YaRN synthesized
    /// factors, or a constant linear factor) followed by one extra element, the cos/sin magnitude scale.
    /// `None` when the model has none of these.
    pub fn rope_factor_table(&self, g: &GgufFile) -> Option<Vec<f32>> {
        let mut v = match (g.tensor("rope_freqs.weight"), &self.rope_yarn_factors) {
            (Some(t), Some(yf)) => {
                let mut base = g.try_tensor_to_f32(t).ok()?;
                for (a, &b) in base.iter_mut().zip(yf) {
                    *a *= b;
                }
                base
            }
            (Some(t), None) => g.try_tensor_to_f32(t).ok()?,
            (None, Some(yf)) => yf.clone(),
            (None, None) if self.rope_linear_factor != 1.0 => vec![self.rope_linear_factor; (self.n_rot / 2).max(1)],
            (None, None) => return None,
        };
        v.push(self.rope_mscale);
        Some(v)
    }

    pub fn supports_native_gguf(g: &GgufFile) -> bool {
        Self::from_gguf(g).is_ok()
    }

    /// Refuses sizes that no tensor of the file can back: they become buffer sizes, and an allocation of terabytes
    /// aborts the process. Deliberately loose (anything up to 2^20 passes), so that unusual but working models are never
    /// turned away; tensors that do not match the metadata are caught where they are used. A RoPE width above the head
    /// width is cut to it instead.
    fn check_sizes(&mut self, g: &GgufFile) -> Result<(), EngineError> {
        let widest = g.tensors.iter().flat_map(|t| t.ne).max().unwrap_or(0) as usize;
        let cap = widest.max(1 << 20);
        let mut sizes = vec![
            ("embedding length", Some(self.n_embd)),
            ("feed-forward length", Some(self.n_ff)),
            ("head size", self.n_head.checked_mul(self.head_dim)),
            ("KV head size", self.n_head_kv.checked_mul(self.head_dim)),
            ("per-layer embedding length", Some(self.per_layer_dim)),
            ("deepstack layer count", Some(self.n_deepstack)),
        ];
        if let Some(m) = &self.moe {
            sizes.push(("expert feed-forward length", m.n_used.checked_mul(m.n_ff_exp)));
            sizes.push(("shared expert feed-forward length", Some(m.n_ff_shexp)));
        }
        for k in &self.layer_kinds {
            match *k {
                LayerKind::FullAttn {
                    n_head_kv,
                    head_dim,
                    n_head,
                    ..
                } => sizes.push(("head size", n_head.max(n_head_kv).checked_mul(head_dim))),
                LayerKind::ShortConv { l_cache } => sizes.push(("conv length", Some(l_cache))),
                LayerKind::DeltaNet {
                    n_k_heads,
                    n_v_heads,
                    state_dim,
                    k_conv,
                } => {
                    sizes.push(("state size", n_k_heads.max(n_v_heads).checked_mul(state_dim)));
                    sizes.push(("conv length", Some(k_conv)));
                }
            }
        }
        for (what, n) in sizes {
            if n.is_none_or(|n| n > cap) {
                return Err(EngineError::Unsupported(format!(
                    "{}: {what} {} is larger than any tensor in the file",
                    self.arch,
                    n.map_or("overflow".into(), |n| n.to_string())
                )));
            }
        }
        if self.n_rot > self.head_dim {
            eprintln!(
                "raptor: rope.dimension_count {} is above the head width, using {}",
                self.n_rot, self.head_dim
            );
            self.n_rot = self.head_dim;
        }
        Ok(())
    }

    pub fn from_gguf(g: &GgufFile) -> Result<Self, EngineError> {
        let arch = g
            .architecture()
            .ok_or_else(|| EngineError::Unsupported("no architecture".into()))?
            .to_string();
        let Some(spec) = arch_spec(&arch) else {
            return Err(EngineError::Unsupported(format!(
                "architecture '{arch}' (native engine supports {})",
                supported_arch_list()
            )));
        };
        if arch == "dream" && mask_drafts(g).is_none() {
            return Err(EngineError::Unsupported(
                "Dream models generate by diffusion only; of the files labelled so, Nemotron-Labs-Diffusion works".into(),
            ));
        }
        let req = |s: &str| g.arch_u64(s).ok_or_else(|| EngineError::Unsupported(format!("missing {arch}.{s}")));
        let array = |key: &str| g.ints(&format!("{arch}.{key}")).map(Vec::as_slice);
        let number = |key: &str| g.arch_u64(key).map(|v| v as usize);
        let swa_pat = array("attention.sliding_window_pattern");
        let period = number("attention.sliding_window_pattern");
        let keys = number("attention.head_count_kv");
        let dim = number("attention.key_length");
        let rotary = number("rope.dimension_count");
        let local_rot = number("rope.dimension_count_swa");
        let local_dim = if spec.layout == LayerLayout::Gemma4 {
            if swa_pat.is_none() {
                return Err(EngineError::Unsupported(format!("{arch} without sliding_window_pattern")));
            }
            req("attention.key_length_swa")? as usize
        } else {
            0
        };
        let mut grid = ModelGrid {
            layout: match spec.layout {
                LayerLayout::UniformAttn => 0,
                LayerLayout::PeriodicSwa => 1,
                LayerLayout::Gemma4 => 2,
                LayerLayout::ShortConvHybrid => 3,
                LayerLayout::DeltaNetHybrid => 4,
            },
            gate: match spec.attn_gate {
                AttnGateStyle::None => 0,
                AttnGateStyle::InterleavedQ => 1,
                AttnGateStyle::HeadScalar => 2,
                AttnGateStyle::ElemProj => 3,
            },
            looped: spec.looped,
            custom: spec.custom_exec,
            global_nope: spec.nope_global,
            factors: spec.use_rope_factors,
            tensors: g.tensors.len(),
            blocks: req("block_count")? as usize,
            draft: number("nextn_predict_layers").unwrap_or_default(),
            repeats: number("num_loops").unwrap_or(1),
            width: req("embedding_length")? as usize,
            heads: number("attention.head_count")
                .or_else(|| array("attention.head_count")?.first().map(|v| *v as usize))
                .ok_or_else(|| EngineError::Unsupported(format!("missing {arch}.attention.head_count")))?,
            keys: keys.unwrap_or_default(),
            explicit_keys: keys.is_some(),
            dim: dim.unwrap_or_default(),
            explicit_dim: dim.is_some(),
            rotary: rotary.unwrap_or_default(),
            explicit_rot: rotary.is_some(),
            local_dim,
            local_rot: local_rot.unwrap_or_default(),
            explicit_local_rot: local_rot.is_some(),
            period: period.unwrap_or_default(),
            explicit_period: period.is_some(),
            pattern_len: swa_pat.map_or(0, <[i64]>::len),
            window: number("attention.sliding_window").unwrap_or_default(),
            shared: number("attention.shared_kv_layers").unwrap_or_default(),
            interval: number("full_attention_interval").unwrap_or(4),
            ..Default::default()
        };
        match grid.prepare(&arch) {
            0 => {}
            1 => {
                return Err(EngineError::Unsupported(format!(
                    "{arch}.block_count is {}, but the file has {} tensors",
                    grid.blocks, grid.tensors
                )))
            }
            2 => return Err(EngineError::Unsupported("zero head count or embedding length".into())),
            3 => return Err(EngineError::Unsupported(format!("{arch}.num_loops {}", grid.repeats))),
            4 => {
                return Err(EngineError::Unsupported(
                    "gemma2 27B (query_pre_attn_scalar needs a folded attention scale, not supported)".into(),
                ))
            }
            5 => return Err(EngineError::Unsupported(format!("{arch} without a sliding window"))),
            _ => return Err(EngineError::Unsupported(format!("{arch} attention layout"))),
        }
        // Derive bounded counts before asking any other parser to allocate per-layer arrays.
        let canvas = (arch == "diffusion-gemma")
            .then(|| CanvasConfig::from_gguf(g, grid.blocks))
            .transpose()?;
        let (n_layer, n_layer_phys, n_embd, n_head, head_dim) = (grid.layers, grid.physical, grid.width, grid.heads, grid.dim);
        let (layer_src, mhc) = if arch == "sensenova_loop" {
            let (src, mhc) = TwoStreams::from_gguf(g, &arch, n_layer)?;
            (src, Some(mhc))
        } else {
            ((0..n_layer).map(|i| i % n_layer_phys.max(1)).collect(), None)
        };
        let skip_loop_final_norm = spec.looped && g.get_bool(&format!("{arch}.skip_loop_final_norm")).unwrap_or(false);
        let embd = g
            .tensor("token_embd.weight")
            .ok_or_else(|| EngineError::Unsupported("no token_embd.weight".into()))?;

        let rope_base_main = g.arch_f64("rope.freq_base").unwrap_or(10000.0) as f32;
        let rope_base_swa =
            g.arch_f64("rope.freq_base_swa")
                .map(|v| v as f32)
                .unwrap_or(if grid.gemma_base { 10000.0 } else { rope_base_main });
        let has_post_norms = spec.may_have_post_norms && g.tensor("blk.0.post_attention_norm.weight").is_some();
        let rope_scaling_type = g.arch_str("rope.scaling.type");
        let rope_linear_factor = if arch == "gemma3" && rope_scaling_type == Some("linear") {
            g.arch_f64("rope.scaling.factor")
                .map(|f| f as f32)
                .filter(|f| *f > 0.0)
                .unwrap_or(1.0)
        } else {
            1.0
        };
        let (rope_yarn_factors, rope_yarn_mscale) = if rope_scaling_type == Some("yarn") && !spec.allows_custom_rope_scaling {
            let factor = g.arch_f64("rope.scaling.factor").map(|v| v as f32).unwrap_or(1.0);
            if (factor - 1.0).abs() > 1e-6 && factor > 0.0 {
                let n_rot_y = g
                    .arch_u64("rope.dimension_count")
                    .map(|v| v as usize)
                    .unwrap_or(head_dim)
                    .min(head_dim)
                    .min(1 << 20);
                let n_ctx_orig = g
                    .arch_u64("rope.scaling.original_context_length")
                    .or_else(|| g.arch_u64("context_length"))
                    .unwrap_or(4096) as f32;
                let beta_fast = g.arch_f64("rope.scaling.yarn_beta_fast").unwrap_or(32.0) as f32;
                let beta_slow = g.arch_f64("rope.scaling.yarn_beta_slow").unwrap_or(1.0) as f32;
                let log_mul = g
                    .arch_f64("rope.scaling.yarn_log_multiplier")
                    .unwrap_or(if arch == "dream" { 1.0 } else { 0.0 }) as f32;
                let attn_factor = g
                    .arch_f64("rope.scaling.attn_factor")
                    .map(|v| v as f32)
                    .filter(|&v| v > 0.0)
                    .unwrap_or(1.0);
                let get_mscale = |s: f32, m: f32| if s <= 1.0 { 1.0 } else { 0.1 * m * s.ln() + 1.0 };
                let yarn_mscale = attn_factor
                    * if log_mul != 0.0 {
                        get_mscale(factor, 1.0) / get_mscale(factor, log_mul)
                    } else {
                        get_mscale(factor, 1.0)
                    };
                let corr_dim =
                    |rot: f32| (n_rot_y as f32) * (n_ctx_orig / (rot * 2.0 * std::f32::consts::PI)).ln() / (2.0 * rope_base_main.ln());
                // gpt-oss was trained with the unrounded range (`truncate: false`), which GGUF files don't record.
                let (low, high) = match arch.as_str() {
                    "gpt-oss" => (corr_dim(beta_fast), corr_dim(beta_slow)),
                    _ => (corr_dim(beta_fast).floor(), corr_dim(beta_slow).ceil()),
                };
                let (low, high) = (low.max(0.0), high.min((n_rot_y.saturating_sub(1)) as f32));
                let inv_range = 1.0 / (high - low).max(0.001);
                let freq_scale = 1.0 / factor;
                let factors: Vec<f32> = (0..(n_rot_y / 2).max(1))
                    .map(|i| {
                        let y = (i as f32 - low) * inv_range;
                        let ramp = 1.0 - y.clamp(0.0, 1.0);
                        let eff_scale = freq_scale * (1.0 - ramp) + ramp;
                        1.0 / eff_scale
                    })
                    .collect();
                (Some(factors), Some(yarn_mscale))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        grid.yarn = rope_yarn_factors.is_some();
        grid.has_freqs = grid.yarn || g.tensor("rope_freqs.weight").is_some();
        grid.linear = rope_linear_factor != 1.0;
        let layer_keys = array("attention.head_count_kv");
        let recurrent = array("attention.recurrent_layers");
        let conv = LayerKind::ShortConv {
            l_cache: number("shortconv.l_cache").unwrap_or(3),
        };
        let delta = LayerKind::DeltaNet {
            n_k_heads: number("ssm.group_count").unwrap_or(16),
            n_v_heads: number("ssm.time_step_rank").unwrap_or(32),
            state_dim: number("ssm.state_size").unwrap_or(128),
            k_conv: number("ssm.conv_kernel").unwrap_or(4),
        };
        let mut layer_kinds = Vec::with_capacity(n_layer);
        for index in 0..n_layer {
            let tensor_index = if spec.layout == LayerLayout::UniformAttn {
                index % n_layer_phys.max(1)
            } else {
                index
            };
            let lookup = |name: &str| g.tensor(&format!("blk.{tensor_index}.{name}.weight"));
            let flag = |entries: Option<&[i64]>| entries.and_then(|v| v.get(index)).map_or(2, |v| u8::from(*v != 0));
            let mut step = ModelStep {
                index,
                pattern: flag(swa_pat),
                recurrent: flag(recurrent),
                local_keys: layer_keys.and_then(|v| v.get(index)).copied().unwrap_or(0) as usize,
                gate_tensor: matches!(spec.attn_gate, AttnGateStyle::ElemProj | AttnGateStyle::HeadScalar) && lookup("attn_gate").is_some(),
                norm_tensor: !matches!(spec.layout, LayerLayout::Gemma4 | LayerLayout::DeltaNetHybrid) && lookup("attn_q_norm").is_some(),
                ..Default::default()
            };
            if spec.layout == LayerLayout::Gemma4 {
                step.q_rows = lookup("attn_q")
                    .ok_or_else(|| EngineError::Unsupported(format!("missing blk.{index}.attn_q.weight")))?
                    .ne[1] as usize;
                if let Some(keys) = lookup("attn_k") {
                    step.key_tensor = true;
                    step.k_rows = keys.ne[1] as usize;
                }
            }
            match grid.next_layer(&mut step) {
                0 => {}
                9 => return Err(EngineError::Unsupported("gemma4 shared-KV layout".into())),
                _ => {
                    return Err(EngineError::Unsupported(format!(
                        "{arch} invalid attention geometry at layer {index}"
                    )))
                }
            }
            layer_kinds.push(match step.kind {
                1 => conv,
                2 => delta,
                _ => LayerKind::FullAttn {
                    n_head_kv: step.keys,
                    head_dim: step.dim,
                    n_head: step.heads,
                    n_rot: step.rotary,
                    writes_kv: step.writer,
                    gated_q: step.interleaved,
                    qk_norm: step.norm,
                    kv_layer_idx: step.slot,
                    sliding_window: step.window,
                    rope_base: if step.local { rope_base_swa } else { rope_base_main },
                    use_rope_factors: step.factors,
                    head_gate: step.scalar_gate,
                    attn_gate: step.vector_gate,
                },
            });
        }

        let output_norm_name = if arch == "qwen4exp" {
            // No output norm: the final hyper-connection mixer (`output_hc_*`) takes its place.
            String::new()
        } else if g.tensor("output_norm.weight").is_some() {
            "output_norm.weight".to_string()
        } else if g.tensor("token_embd_norm.weight").is_some() {
            "token_embd_norm.weight".to_string()
        } else {
            return Err(EngineError::Unsupported("missing output_norm/token_embd_norm".into()));
        };
        let pre_norms = spec.pre_norms;
        let ffn_norm_suffix = spec.ffn_norm_suffix.to_string();

        let moe = match spec.moe {
            MoeStyle::Softmax | MoeStyle::SigmoidShared => true,
            MoeStyle::SoftmaxOptional | MoeStyle::Gemma4Optional => g.arch_u64("expert_count").unwrap_or(0) > 0,
            MoeStyle::None | MoeStyle::Custom => false,
        };
        let moe = if moe {
            let n_expert = req("expert_count")? as usize;
            let n_used = req("expert_used_count")? as usize;
            let n_ff_exp = g
                .arch_u64("expert_feed_forward_length")
                .or_else(|| {
                    g.ints(&format!("{arch}.expert_feed_forward_length"))
                        .and_then(|a| a.first().map(|&v| v as u64))
                })
                .map(|v| v as usize)
                .unwrap_or_else(|| req("feed_forward_length").map(|v| v as usize / n_used.max(1)).unwrap_or(0));
            let gemma4 = spec.moe == MoeStyle::Gemma4Optional;
            let sigmoid_shared = spec.moe == MoeStyle::SigmoidShared;
            if geometry::expert_width(n_expert, n_used, n_ff_exp, sigmoid_shared, gemma4) == 0 {
                return Err(EngineError::Unsupported(format!(
                    "{arch} with {n_expert} experts / {n_used} used / ffn {n_ff_exp}"
                )));
            }
            let leading_dense = if sigmoid_shared {
                g.arch_u64("leading_dense_block_count").unwrap_or(0) as usize
            } else {
                0
            };
            let n_ff_shexp = if !gemma4 {
                let raw = g
                    .arch_u64("expert_shared_feed_forward_length")
                    .map(|v| v as usize)
                    .unwrap_or_else(|| {
                        if sigmoid_shared {
                            number("expert_shared_count").unwrap_or_default().saturating_mul(n_ff_exp)
                        } else {
                            0
                        }
                    });
                if raw > 0 && leading_dense < n_layer && g.tensor(&format!("blk.{leading_dense}.ffn_gate_shexp.weight")).is_some() {
                    raw
                } else {
                    0
                }
            } else {
                0
            };
            let scale = if !gemma4 {
                g.arch_f64("expert_weights_scale")
                    .map(|v| v as f32)
                    .filter(|&v| v != 0.0)
                    .unwrap_or(1.0)
            } else {
                1.0
            };
            let norm_weights = if sigmoid_shared {
                g.get_bool(&format!("{arch}.expert_weights_norm")).unwrap_or(true)
            } else {
                true
            };
            let sigmoid = if sigmoid_shared {
                // llama.cpp: 0 = NONE (defaults to SIGMOID), 1 = SOFTMAX, 2 = SIGMOID
                g.arch_u64("expert_gating_func").unwrap_or(0) != 1
            } else {
                false
            };
            let gate_name = if gemma4 {
                "ffn_gate_up_exps.weight"
            } else {
                "ffn_gate_exps.weight"
            };
            if leading_dense < n_layer
                && (g.tensor(&format!("blk.{leading_dense}.{gate_name}")).is_none()
                    || g.tensor(&format!("blk.{leading_dense}.ffn_gate_inp.weight")).is_none())
            {
                return Err(EngineError::Unsupported(format!("{arch} without stacked expert tensors")));
            }
            // A dense layer among the routed ones (mlp_only_layers after leading_dense) is not handled.
            if (leading_dense..n_layer).any(|i| g.tensor(&format!("blk.{i}.{gate_name}")).is_none()) {
                return Err(EngineError::Unsupported(format!("{arch} with dense layers")));
            }
            Some(MoeConfig {
                n_expert,
                n_used,
                n_ff_exp,
                scale,
                gemma4,
                sigmoid,
                norm_weights,
                leading_dense,
                n_ff_shexp,
                bias_on_logit: sigmoid_shared && spec.router_bias_on_logit,
            })
        } else {
            None
        };
        let hadamard = PrismHadamardConfig::from_gguf(g)?;
        let mut cfg = ModelConfig {
            n_layer,
            n_layer_phys,
            layer_src,
            mhc,
            skip_loop_final_norm,
            n_kv_layers: grid.slots.max(1),
            n_embd,
            n_ff: match &moe {
                Some(m) if !m.gemma4 && m.leading_dense == 0 => m.n_used * m.n_ff_exp,
                _ => match req("feed_forward_length") {
                    Ok(v) => v as usize,
                    // Per-layer widths (Gemma 4 E-models, NemoChonk): the widest FFN sizes the scratch buffers.
                    Err(e) => g
                        .ints(&format!("{arch}.feed_forward_length"))
                        .and_then(|a| a.iter().copied().max())
                        .map(|v| v.max(0) as usize)
                        .or_else(|| {
                            (0..n_layer_phys)
                                .filter_map(|i| g.tensor(&format!("blk.{i}.ffn_gate.weight")))
                                .map(|t| t.ne[1] as usize)
                                .max()
                        })
                        // Only routed experts (ZAYA1).
                        .or_else(|| g.arch_u64("expert_feed_forward_length").map(|v| v as usize))
                        .ok_or(e)?,
                },
            },
            n_head,
            n_head_kv: grid.widest.max(1),
            head_dim,
            n_rot: grid.rotary,
            rope_base: rope_base_main,
            eps: g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32,
            n_ctx_train: g.arch_u64("context_length").unwrap_or(2048) as usize,
            n_vocab: embd.n_rows(),
            rope_mode: spec.rope_mode,
            qkv_bias: g.tensor("blk.0.attn_q.bias").is_some(),
            tied_output: g.tensor("output.weight").is_none(),
            output_norm_name,
            ffn_norm_suffix,
            layer_kinds,
            is_hybrid: grid.hybrid,
            has_post_norms,
            hadamard,
            moe,
            per_layer_dim: if spec.layout == LayerLayout::Gemma4 && canvas.is_none() {
                g.arch_u64("embedding_length_per_layer_input").unwrap_or(0) as usize
            } else {
                0
            },
            logit_softcap: g.arch_f64("final_logit_softcapping").map(|v| v as f32).unwrap_or(0.0),
            // Gemma 3 27B (62 layers) scales scores by 1/sqrt(n_embd / n_head) instead of 1/sqrt(head_dim).
            attn_scale: if spec.layout == LayerLayout::Gemma4 {
                Some(1.0)
            } else if let Some(s) = g.arch_f64("attention.scale").map(|v| v as f32).filter(|&v| v > 0.0) {
                Some(s)
            } else if arch == "gemma3" && n_layer == 62 {
                Some(1.0 / ((n_embd / n_head) as f32).sqrt())
            } else {
                None
            },
            layer_out_scale: if spec.layout == LayerLayout::Gemma4 {
                // DiffusionGemma has a second set for the text; the usual one is for the canvas.
                let name = if canvas.is_some() {
                    "enc_layer_output_scale"
                } else {
                    "layer_output_scale"
                };
                (0..n_layer).map(|i| scalar(g, &format!("blk.{i}.{name}.weight"))).collect()
            } else {
                Vec::new()
            },
            act_gelu: spec.act_gelu,
            gelu_erf: spec.gelu_erf,
            embd_scale: if spec.scale_embd_sqrt { (n_embd as f32).sqrt() } else { 1.0 },
            embd_norm: spec.embd_rms_norm,
            post_eps: if spec.post_norm_eps > 0.0 {
                spec.post_norm_eps
            } else {
                g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32
            },
            logit_scale: if spec.logit_scale {
                g.arch_f64("logit_scale").map(|v| v as f32).filter(|v| *v > 0.0).unwrap_or(1.0)
            } else {
                1.0
            },
            rope_linear_factor,
            attn_softcap: g.arch_f64("attn_logit_softcapping").map(|v| v as f32).unwrap_or(0.0),
            pre_norms,
            rope_mscale: if let Some(ym) = rope_yarn_mscale {
                ym
            } else if spec.use_rope_mscale {
                g.arch_f64("rope.scaling.attn_factor")
                    .map(|v| v as f32)
                    .filter(|v| *v > 0.0)
                    .unwrap_or(1.0)
            } else {
                1.0
            },
            rope_yarn_factors,
            attn_temp: attn_temp(g, &arch),
            mask_drafts: mask_drafts(g),
            canvas,
            n_deepstack: g.arch_u64("n_deepstack_layers").unwrap_or(0) as usize,
            rope_sections: g
                .ints(&format!("{arch}.rope.dimension_sections"))
                .filter(|v| spec.use_rope_sections && v.len() == 4 && v.iter().all(|&x| x >= 0))
                .map(|v| [v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize]),
            arch,
        };

        cfg.check_sizes(g)?;
        if !spec.allows_custom_rope_scaling
            && cfg.rope_linear_factor == 1.0
            && cfg.rope_yarn_factors.is_none()
            && g.arch_f64("rope.scaling.factor").is_some_and(|f| (f - 1.0).abs() > 1e-6)
        {
            return Err(EngineError::Unsupported("rope scaling".into()));
        }

        // Check all trunk 2D weight tensor types are supported by our kernels
        for t in &g.tensors {
            if t.n_dims == 2 {
                // Skip MTP extra layers (blk.{n_layer_phys}..)
                if let Some(rest) = t.name.strip_prefix("blk.") {
                    if let Some((num, _)) = rest.split_once('.') {
                        if num.parse::<usize>().is_ok_and(|idx| idx >= n_layer_phys) {
                            continue;
                        }
                    }
                }
                if (t.name.starts_with("blk.") || t.name == "output.weight" || t.name == "token_embd.weight")
                    && !raptor_cpu::gemv::supported(t.ty)
                {
                    return Err(EngineError::Unsupported(format!("tensor {} has type {}", t.name, t.ty.name())));
                }
            } else if t.name.ends_with("_exps.weight") && !raptor_cpu::gemv::supported(t.ty) {
                return Err(EngineError::Unsupported(format!("tensor {} has type {}", t.name, t.ty.name())));
            }
        }
        Ok(cfg)
    }
}
