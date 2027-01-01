//! Memory planning at load: backend, expert layers in host memory, KV pages and context.

use super::*;

/// Headroom left free after attaching the HIP MTP head (driver and runtime allocations).
#[cfg(feature = "hip")]
pub(super) const HIP_MTP_MARGIN: u64 = 128 * 1024 * 1024;

#[cfg(feature = "hip")]
pub(super) fn vram_free_bytes() -> Option<u64> {
    let tel = raptor_sysfs::amdgpu::discover_amd_gpu()?.telemetry();
    (tel.vram_total_bytes > 0).then(|| tel.effective_free_bytes())
}

/// The backend a load really uses: HIP falls back to Vulkan for architectures without a HIP path, and for models
/// whose weights exceed free VRAM unless the HIP executor spills experts itself.
pub(crate) fn effective_backend(g: &GgufFile, cfg: &ModelConfig, backend: BackendKind, log: bool) -> BackendKind {
    if backend != BackendKind::Hip {
        return backend;
    }
    let spec = cfg.spec();
    if !spec.hip_supported {
        note!(log, "raptor: {} runs on Vulkan (no HIP path yet)", cfg.arch);
        return BackendKind::Vulkan;
    }
    let spills = spec.hip_spills_experts || cfg.moe.is_some_and(|m| m.gemma4);
    if !spills && vram_total_free().is_some_and(|free| g.file_len() + (1536 << 20) > free) {
        note!(log, "raptor: {} runs on Vulkan (weights exceed free VRAM)", cfg.arch);
        return BackendKind::Vulkan;
    }
    backend
}

/// Free GPU memory the loader budgets against for `backend` (see `placement_free_vram`).
pub(crate) fn load_free_vram(backend: BackendKind) -> Option<u64> {
    placement_free_vram(backend)
}

/// Memory plan of a model load: how many MoE layers keep their experts in host memory, the KV cache size and the
/// context that fits. `Engine::load` and `fit::assess` both use it, so a fit estimate matches a real load.
#[derive(Clone, Debug)]
pub(crate) struct MemPlan {
    pub n_cpu_moe: usize,
    /// Weight bytes budgeted as device-resident (file size less host-side experts; for qwen4exp its minimum resident set).
    pub weight_bytes: u64,
    pub hip_kv_mode: u32,
    pub swa_plan: Option<crate::swa_pool::SwaPlan>,
    pub n_pages: usize,
    pub max_ctx: usize,
    pub page_bytes: u64,
    /// One-off KV bytes outside the pages (sliding-window rings).
    pub fixed_kv_bytes: u64,
    pub kv_format: &'static str,
    pub kv_bytes: u64,
}

/// The plan for `req_ctx` tokens. The experts kept in host memory are first chosen by a fixed reserve
/// (`choose_n_cpu_moe`); when the requested context does not fit next to them, more layers' experts move out, up to
/// three quarters of the MoE layers (a card with nearly all of them outside ran into the GPU watchdog).
pub(crate) fn plan_memory(
    g: &GgufFile,
    cfg: &ModelConfig,
    backend: BackendKind,
    req_ctx: usize,
    kv_pages: usize,
    free_vram: Option<u64>,
    log: bool,
) -> Result<MemPlan, EngineError> {
    let n0 = choose_n_cpu_moe(g, &cfg.arch, backend, free_vram, log);
    let plan = |n: usize, log: bool| plan_memory_with(g, cfg, backend, req_ctx, kv_pages, free_vram, n, log);
    let base = plan(n0, false)?;
    let want = req_ctx.min(cfg.n_ctx_train.max(2048));
    let pinned = std::env::var_os("RAPTOR_N_CPU_MOE").is_some();
    let most = moe_layer_count(g, &cfg.arch) * 3 / 4;
    let (mut best, mut ctx) = (n0, base.max_ctx);
    if !pinned && base.max_ctx < want && matches!(backend, BackendKind::Vulkan | BackendKind::Hip) && base.page_bytes > 0 {
        for n in n0 + 1..=most {
            let c = plan(n, false)?.max_ctx;
            if c > ctx {
                (best, ctx) = (n, c);
            }
            if ctx >= want {
                break;
            }
        }
    }
    if best != n0 {
        note!(
            log,
            "raptor: a {ctx}-token context needs the experts of {best} layers in host memory instead of {n0} ({} tokens fit with those): slower, a smaller --max-ctx keeps more in VRAM",
            base.max_ctx
        );
    }
    plan(best, log)
}

#[allow(clippy::too_many_arguments)]
fn plan_memory_with(
    g: &GgufFile,
    cfg: &ModelConfig,
    backend: BackendKind,
    req_ctx: usize,
    kv_pages: usize,
    free_vram: Option<u64>,
    n_cpu_moe: usize,
    log: bool,
) -> Result<MemPlan, EngineError> {
    let spec = cfg.spec();
    let mut max_ctx = req_ctx.min(cfg.n_ctx_train.max(2048));
    let mut weight_bytes = g.file_len().saturating_sub(offloaded_expert_bytes(g, &cfg.arch, n_cpu_moe));
    // Vulkan uses the selected paged layout. HIP defaults to packed FP16.
    let generic = !spec.custom_exec;
    // A dense model too big for VRAM keeps its last layers in host memory anyway, and `VkExec` reserves the
    // exact KV before placing layers: let the KV push a few more layers out instead of clamping the context
    // to 2048 (KV capped at a quarter of free VRAM).
    if matches!(backend, BackendKind::Vulkan) && generic && cfg.moe.is_none() {
        // Only for weights that spill anyway (with `VkExec`'s 1 GiB reserve): a model that fits keeps its clamp.
        if let Some(free) = free_vram.filter(|&f| weight_bytes + (1 << 30) > f) {
            weight_bytes = weight_bytes.min(free - free / 4);
        }
    }
    let q8_kv = matches!(backend, BackendKind::Vulkan) && generic;
    // HIP's batch quantized-KV writers pack blocks across the whole row, which matches the per-head readers only
    // when heads are whole 32-value blocks; use FP16 otherwise.
    let hip_kv_mode = if matches!(backend, BackendKind::Hip) && generic && cfg.head_dim.is_multiple_of(32) {
        hip_kv_mode_from_env()
    } else {
        0
    };
    let hip_q8 = hip_kv_mode != 0;
    let kv_q8 = q8_kv || hip_q8;
    // u32 words of one 32-value K block plus one V block: 18 for Q8, 14 for K8+V4, 10 for Q4.
    let kv_pair_words: u64 = if q8_kv {
        vk_kv_pair_words()
    } else {
        match hip_kv_mode {
            2 | 4 => 14,
            3 | 5 => 10,
            6 => 8,
            _ => 18,
        }
    };
    let kv_gtt = q8_kv && std::env::var("RAPTOR_KV_GTT").is_ok();
    // Sliding-window layers keep a small ring per sequence instead of a page per logical page.
    let mut swa_plan = if matches!(backend, BackendKind::Vulkan | BackendKind::Hip) && generic && !kv_gtt {
        crate::swa_pool::SwaPlan::for_model(cfg, max_ctx, matches!(backend, BackendKind::Vulkan))
    } else {
        None
    };
    let mut budget_offset = 0u64;
    let mut swa_pool_bytes = 0u64;
    let clamp = matches!(backend, BackendKind::Vulkan | BackendKind::Hip);
    let mut host_budget = false;
    // Bytes per page of the largest single Vulkan buffer, when that is only part of `page_bytes`.
    let mut vk_buffer_page_bytes: Option<u64> = None;
    let page_bytes = if cfg.arch == "xing4_0" || cfg.arch == "deepseek2" {
        let x = crate::xing_exec::XingConfig::from_gguf(g)?;
        let hd = x.kv_rank + x.n_rot;
        // Both GPU pipelines keep the MLA latent cache in VRAM as FP16 (the Vulkan host f32 copy is
        // only built for the CPU fallback), so budget it against free VRAM.
        if matches!(backend, BackendKind::Hip | BackendKind::Vulkan) {
            PAGE_TOKENS as u64 * x.n_layer as u64 * hd as u64 * 2
        } else {
            host_budget = true;
            PAGE_TOKENS as u64 * x.n_layer as u64 * hd as u64 * 4
        }
    } else if cfg.arch == "qwen4exp" {
        // The CPU executor keeps its own contiguous KV and the pager pages are bookkeeping only; the Vulkan one
        // holds the KV and indexer caches in VRAM next to the dense weights, so budget them like other models
        // (the routed experts take whatever VRAM is left, see `Qwen4VkExec::new`).
        match (backend, crate::qwen4_exec::Qwen4Mem::from_gguf(g, crate::qwen4_vk_batch())) {
            (BackendKind::Vulkan, Some(plan)) => {
                weight_bytes = plan.min_resident() + crate::qwen4_exec::Qwen4Mem::vision_reserve(g);
                vk_buffer_page_bytes = Some(plan.kv_buffer_page_bytes);
                plan.page_bytes
            }
            _ => 0,
        }
    } else if cfg.arch.starts_with("nemotron_h") {
        // The executor keeps its own KV for the few attention layers.
        0
    } else if matches!(cfg.arch.as_str(), "dory2" | "zaya1") {
        // One KV per attention layer (and loop), in buffers of their own. The CPU executor grows its KV as needed.
        #[cfg(feature = "vulkan")]
        let page = if matches!(backend, BackendKind::Vulkan) {
            let (all, largest) = if cfg.arch == "zaya1" {
                crate::zaya_vk::kv_page_bytes(g)?
            } else {
                crate::dory2_vk::kv_page_bytes(g)?
            };
            vk_buffer_page_bytes = Some(largest);
            all
        } else {
            0
        };
        #[cfg(not(feature = "vulkan"))]
        let page = 0;
        page
    } else if crate::delta_mla_exec::is_delta_mla(&cfg.arch) {
        // The MLA latents. The executor places the experts in the VRAM that is left.
        #[cfg(feature = "vulkan")]
        let page = if matches!(backend, BackendKind::Vulkan) {
            let (all, largest) = crate::delta_mla_vk::kv_page_bytes(g)?;
            vk_buffer_page_bytes = Some(largest);
            let resident = |t: &&raptor_gguf::TensorInfo| !t.name.contains("_exps.") && t.name != "token_embd.weight";
            weight_bytes = g.tensors.iter().filter(resident).map(|t| t.n_bytes).sum::<u64>() + (1 << 30);
            all
        } else {
            0
        };
        #[cfg(not(feature = "vulkan"))]
        let page = 0;
        page
    } else if cfg.arch == "nemochonk" {
        // 8 MQA layers (1 KV head x 256) with tiny KV footprint; NemoChonkVkExec budgets VRAM + GTT MoE directly.
        0
    } else if cfg.arch == "inkling2_loop" {
        let (growth, swa) = inkling_kv_plan(g, max_ctx);
        budget_offset = swa;
        growth
    } else if let Some(plan) = &mut swa_plan {
        let (global, swa) = kv_page_bytes_split(cfg, kv_q8, kv_pair_words, &plan.layer_swa);
        // Room for the rings once the requested context has its pages, and (dense Vulkan models, see
        // `VkExec`'s placement) without pushing layers to host memory.
        if let (Some(free), Some(budget)) = (free_vram, vram_kv_budget(backend, free_vram, weight_bytes)) {
            let pages = (max_ctx.div_ceil(PAGE_TOKENS) as u64 + 16) * global;
            let mut room = budget.saturating_sub(pages);
            if matches!(backend, BackendKind::Vulkan) && cfg.moe.is_none() {
                room = room.min(free.saturating_sub(g.file_len() + pages + (512 << 20)));
            }
            plan.fit_leases(swa * plan.ring_pages as u64, room);
        }
        swa_pool_bytes = swa * plan.pool_pages() as u64;
        budget_offset += swa_pool_bytes;
        note!(
            log,
            "raptor: SWA KV pool: {} leases x {} pages ({} MiB) for the sliding-window layers",
            plan.n_leases,
            plan.ring_pages,
            swa_pool_bytes >> 20
        );
        global
    } else {
        kv_page_bytes(cfg, kv_q8, kv_pair_words, true)
    };
    let mut n_pages = kv_pages.max(max_ctx.div_ceil(PAGE_TOKENS) + 16);
    if cfg.canvas.is_some() {
        // One request at a time, and the text of the last one.
        n_pages = n_pages.min(2 * max_ctx.div_ceil(PAGE_TOKENS) + 16);
    }
    // Shrink the context rather than overcommitting VRAM.
    if (kv_gtt || clamp) && page_bytes > 0 {
        let budget = if kv_gtt || host_budget {
            host_kv_budget()
        } else {
            vram_kv_budget(backend, free_vram, weight_bytes)
        };
        if let Some(limit) = budget {
            let fixed = if kv_gtt { 0 } else { budget_offset };
            let (pages, ctx) = cap_kv_pages(n_pages, max_ctx, page_bytes, fixed, limit);
            if ctx < max_ctx {
                let location = if kv_gtt { "host RAM" } else { "free VRAM" };
                note!(log, "raptor: requested max_ctx {max_ctx} does not fit in {location}; using {ctx}");
                max_ctx = ctx;
            }
            // A GTT pool must really fit the minimum context or every request
            // would fail with KvExhausted. Device placement may spill weights.
            if kv_gtt && pages as u64 > limit / page_bytes {
                let fit = limit / page_bytes;
                return Err(EngineError::Backend(format!(
                    "RAPTOR_KV_GTT: available host RAM fits {fit} KV pages, the minimum {max_ctx}-token context needs {pages}"
                )));
            }
            n_pages = pages;
        }
    }
    // A single Vulkan storage buffer cannot be addressed past 4 GiB: a larger KV pool silently reads
    // garbage for the layers beyond that point (found as incoherent output on Qwen3-4B at 32k context).
    if matches!(backend, BackendKind::Vulkan) && !host_budget && page_bytes > 0 {
        let (pages, ctx) = cap_kv_pages_for_vulkan_fixed(n_pages, max_ctx, vk_buffer_page_bytes.unwrap_or(page_bytes), swa_pool_bytes);
        if ctx < max_ctx {
            note!(
                log,
                "raptor: a {max_ctx}-token context needs a KV buffer over Vulkan's 4 GiB limit; using {ctx}"
            );
        } else if pages < n_pages {
            note!(
                log,
                "raptor: KV pool limited to {pages} pages (Vulkan storage buffers are limited to 4 GiB)"
            );
        }
        n_pages = pages;
        max_ctx = ctx;
    }
    // Use the layout identity directly. TQ3 and HK4V2 have equal sizes but incompatible encodings.
    #[cfg(feature = "vulkan")]
    let vk_format =
        (matches!(backend, BackendKind::Vulkan) && (generic || cfg.arch == "qwen4exp")).then(|| raptor_vk::kv_mode().label(kv_gtt));
    #[cfg(not(feature = "vulkan"))]
    let vk_format = None;
    let kv_format = if let Some(format) = vk_format {
        format
    } else if matches!(backend, BackendKind::CpuAvx2) && generic {
        "f32"
    } else if hip_q8 {
        match hip_kv_mode {
            2 => "k8v4",
            3 => "q4",
            4 => "hk8v4",
            5 => "hq4",
            6 => "hk4v2",
            _ => "q8",
        }
    } else if cfg.arch == "xing4_0" || cfg.arch == "deepseek2" {
        if host_budget {
            "mla-f32-host"
        } else {
            "mla-f16"
        }
    } else if crate::delta_mla_exec::is_delta_mla(&cfg.arch) {
        "mla-f16"
    } else if cfg.arch == "nemochonk" {
        "nemochonk-kv"
    } else if cfg.arch == "dory2" {
        "dory2-kv"
    } else if cfg.arch == "zaya1" {
        "zaya1-kv"
    } else if cfg.arch.starts_with("nemotron_h") {
        "nemotron-h-kv"
    } else if cfg.arch == "inkling2_loop" {
        "inkling-f16"
    } else {
        "f16"
    };
    let kv_bytes = n_pages as u64 * page_bytes;
    Ok(MemPlan {
        n_cpu_moe,
        weight_bytes,
        hip_kv_mode,
        swa_plan,
        n_pages,
        max_ctx,
        page_bytes,
        fixed_kv_bytes: budget_offset,
        kv_format,
        kv_bytes,
    })
}

/// MoE layers whose experts live in host memory (GTT) instead of VRAM, so the rest of the model plus
/// the KV cache and prefill buffers fit. The fixed defaults (8 for Xing up to 11 GiB, otherwise 12) were
/// tuned on a 12 GB card; when less VRAM is free (a desktop using more of it) the count grows until the
/// device-resident weights fit the free VRAM minus a per-model reserve for KV and scratch, because
/// overcommitting makes amdgpu evict buffers to GTT and every kernel thrash. It never goes below the
/// tuned default. `RAPTOR_N_CPU_MOE=N` overrides.
pub(super) fn choose_n_cpu_moe(g: &GgufFile, arch: &str, backend: BackendKind, free_vram: Option<u64>, log: bool) -> usize {
    if let Some(n) = std::env::var("RAPTOR_N_CPU_MOE").ok().and_then(|v| v.parse::<usize>().ok()) {
        return n;
    }
    let Some(spec) = crate::arch::arch_spec(arch) else {
        return 0;
    };
    let fixed = if arch == "xing4_0" && g.file_len() <= 11 * (1u64 << 30) {
        8
    } else {
        spec.default_cpu_moe
    };
    if spec.moe_vram_reserve_mb == 0 {
        return fixed;
    }
    let reserve = spec.moe_vram_reserve_mb << 20;
    let n_layers = moe_layer_count(g, arch);
    // Only HIP and Vulkan place experts on the device.
    if n_layers == 0 || matches!(backend, BackendKind::CpuAvx2) {
        return fixed;
    }
    let Some(free) = free_vram else { return fixed };
    let budget = free.saturating_sub(reserve);
    let sizes = expert_layer_bytes(g, arch);
    let n = expert_overflow(&sizes, g.file_len(), budget, n_layers);
    if n != fixed && log {
        eprintln!(
            "raptor: {} MiB VRAM free: keeping the experts of {n} layers in host memory (default {fixed})",
            free >> 20
        );
    }
    n
}

/// Layers with routed experts that `offloaded_expert_bytes` can move (0 for models that place experts themselves).
fn moe_layer_count(g: &GgufFile, arch: &str) -> usize {
    if crate::arch::arch_spec(arch).is_none_or(|s| s.moe_vram_reserve_mb == 0) {
        return 0;
    }
    if arch == "inkling2_loop" {
        return g.arch_u64("block_count").unwrap_or(0) as usize;
    }
    (0..512)
        .filter(|i| {
            g.tensor(&format!("blk.{i}.ffn_gate_exps.weight")).is_some() || g.tensor(&format!("blk.{i}.ffn_gate_up_exps.weight")).is_some()
        })
        .count()
}

/// Load planning uses matched amdgpu telemetry or the selected Vulkan device's live budget.
/// Without a live budget, the heap minus a desktop reserve remains an estimate, not measured free memory.
pub(super) fn placement_free_vram(backend: BackendKind) -> Option<u64> {
    #[cfg(feature = "vulkan")]
    if matches!(backend, BackendKind::Vulkan) {
        let d = crate::selected_gpu_device().ok()??;
        let telemetry = crate::selected_amd_telemetry(&d);
        return Some(crate::gpu_mem::selected_placement_estimate(&d, telemetry));
    }
    let _ = backend;
    vram_total_free()
}

/// Free GPU-usable memory (bytes) on the AMD GPU (VRAM on discrete cards, VRAM + GTT clamped by
/// available host RAM on APUs), if telemetry is available.
pub(super) fn vram_total_free() -> Option<u64> {
    let tel = raptor_sysfs::amdgpu::discover_amd_gpu()?.telemetry();
    (tel.vram_total_bytes > 0).then(|| tel.effective_free_bytes())
}

/// KV layout of the HIP backend: 0 packed FP16 (the default), 1 Q8, 2 K8+V4, 3 Q4, 4 HK8V4, 5 HQ4.
/// `RAPTOR_KV_QUANT=q8|k8v4|hk8v4|q4|hq4` selects a quantized layout (the same switch as on Vulkan);
/// `RAPTOR_HIP_Q8_KV` alone means Q8.
fn hip_kv_mode_from_env() -> u32 {
    match std::env::var("RAPTOR_KV_QUANT").ok().map(|v| v.to_ascii_lowercase()).as_deref() {
        Some("q8") => 1,
        Some("k8v4") => 2,
        Some("q4") => 3,
        Some("hk8v4") => 4,
        Some("hq4") => 5,
        Some("hk4v2") => 6,
        _ => u32::from(std::env::var("RAPTOR_HIP_Q8_KV").is_ok()),
    }
}

/// u32 words of one K block plus one V block (32 values each) in Vulkan's KV layout: 18 (`q8`), 14 (`k8v4`), 10 (`q4`).
fn vk_kv_pair_words() -> u64 {
    #[cfg(feature = "vulkan")]
    {
        (raptor_vk::kv_k_words() + raptor_vk::kv_v_words()) as u64
    }
    #[cfg(not(feature = "vulkan"))]
    {
        18
    }
}

/// Bytes of one 16-token KV page, split into (global layers, sliding-window layers) by the per-layer SWA mask. `q8` is
/// true for block-quantized or packed Vulkan storage. The selected layout sets `pair_words` per 32 K and V values.
fn kv_page_bytes_split(cfg: &ModelConfig, q8: bool, pair_words: u64, layer_swa: &[bool]) -> (u64, u64) {
    geometry(cfg.kv_layer_dims(), q8, pair_words, layer_swa)
}

/// Vulkan uses per-layer geometry. HIP uses the same dimensions throughout.
pub(super) fn kv_page_bytes(cfg: &ModelConfig, q8: bool, pair_words: u64, per_layer: bool) -> u64 {
    let dims = if per_layer {
        cfg.kv_layer_dims()
    } else {
        vec![(cfg.n_head_kv, cfg.head_dim); cfg.n_kv_layers]
    };
    geometry(dims, q8, pair_words, &[]).0
}

fn geometry(dims: Vec<(usize, usize)>, q8: bool, pair_words: u64, layer_swa: &[bool]) -> (u64, u64) {
    #[cfg(feature = "blood")]
    {
        #[repr(C)]
        struct KvLayer {
            heads: usize,
            dimension: usize,
            sliding: usize,
        }
        unsafe extern "C" {
            fn raptor_kv_geometry(layers: *const KvLayer, count: usize, width: usize, words: u64, sliding: &mut u64) -> u64;
        }
        let layers: Vec<_> = dims
            .into_iter()
            .enumerate()
            .map(|(i, (heads, dimension))| KvLayer {
                heads,
                dimension,
                sliding: usize::from(layer_swa.get(i).copied().unwrap_or(false)),
            })
            .collect();
        let mut sliding = 0;
        let global = crate::blood::checked(unsafe {
            raptor_kv_geometry(
                layers.as_ptr(),
                layers.len(),
                PAGE_TOKENS,
                if q8 { pair_words } else { 0 },
                &mut sliding,
            )
        });
        (global, sliding)
    }
    #[cfg(not(feature = "blood"))]
    {
        let mut global = 0;
        let mut sliding = 0;
        for (i, (heads, dim)) in dims.into_iter().enumerate() {
            let words = if q8 { dim.div_ceil(32) as u64 * pair_words } else { dim as u64 };
            let bytes = PAGE_TOKENS as u64 * heads as u64 * words * 4;
            if layer_swa.get(i).copied().unwrap_or(false) {
                sliding += bytes;
            } else {
                global += bytes;
            }
        }
        (global, sliding)
    }
}

/// Expert tensors placed in GTT/host memory do not consume VRAM, so subtract them from the
/// GGUF file size before budgeting KV cache space.
fn offloaded_expert_bytes(g: &GgufFile, arch: &str, n_cpu: usize) -> u64 {
    if n_cpu == 0 {
        return 0;
    }
    expert_layer_bytes(g, arch).into_iter().take(n_cpu).sum()
}

pub(super) fn expert_overflow(sizes: &[u64], total: u64, budget: u64, maximum: usize) -> usize {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_expert_overflow(layers: *const u64, n: usize, total: u64, budget: u64, maximum: usize) -> usize;
        }
        crate::blood::checked(unsafe { raptor_expert_overflow(sizes.as_ptr(), sizes.len(), total, budget, maximum) })
    }
    #[cfg(not(feature = "blood"))]
    {
        let mut left = total;
        for (i, &size) in sizes.iter().take(maximum).enumerate() {
            if left <= budget {
                return i;
            }
            left = left.saturating_sub(size);
        }
        if left <= budget {
            sizes.len().min(maximum)
        } else {
            maximum
        }
    }
}

// Walk the header once in the executor's offload order, including loop layers.
fn expert_layer_bytes(g: &GgufFile, arch: &str) -> Vec<u64> {
    let mut sizes = Vec::new();
    let is_stacked_moe = crate::arch::arch_spec(arch).is_some_and(|s| s.moe_vram_reserve_mb > 0 && arch != "inkling2_loop");
    if is_stacked_moe {
        let mut layers = Vec::new();
        for i in 0..512 {
            if g.tensor(&format!("blk.{i}.ffn_gate_exps.weight")).is_some()
                || g.tensor(&format!("blk.{i}.ffn_gate_up_exps.weight")).is_some()
            {
                layers.push(i);
            }
        }
        for i in layers.into_iter().rev() {
            let mut sum = 0u64;
            for name in [
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_up_exps.weight",
            ] {
                if let Some(t) = g.tensor(&format!("blk.{i}.{name}")) {
                    sum += t.n_bytes;
                }
            }
            sizes.push(sum);
        }
    } else if arch == "inkling2_loop" {
        let n_phys = g.arch_u64("block_count").unwrap_or(0) as usize;
        let start = g.arch_u64("loop.start").unwrap_or(0) as usize;
        let end = g.arch_u64("loop.end").unwrap_or(0) as usize;
        let mut order: Vec<usize> = (start..end.max(start)).collect();
        order.extend(0..start);
        order.extend(end..n_phys);
        for i in order.into_iter().rev() {
            let mut sum = 0u64;
            for name in ["ffn_gate_up_exps.weight", "ffn_down_exps.weight"] {
                if let Some(t) = g.tensor(&format!("blk.{i}.{name}")) {
                    sum += t.n_bytes;
                }
            }
            sizes.push(sum);
        }
    }
    sizes
}

/// Inkling's VRAM KV cache grows only with full-attention slots; SWA slots are capped rings.
/// Returns (bytes per 16 tokens of growth, one-off bytes for the SWA rings).
fn inkling_kv_plan(g: &GgufFile, max_ctx: usize) -> (u64, u64) {
    let n_phys = g.arch_u64("block_count").unwrap_or(0) as usize;
    let start = g.arch_u64("loop.start").unwrap_or(0) as usize;
    let end = g.arch_u64("loop.end").unwrap_or(0) as usize;
    let passes = g.arch_u64("loop.count").unwrap_or(1) as usize;
    let span = end.saturating_sub(start).max(1);
    let n_slot = n_phys + passes.saturating_sub(1) * span;
    let hd = g.arch_u64("attention.key_length").unwrap_or(128) as usize;
    let n_kv = g
        .ints("inkling2_loop.attention.head_count_kv")
        .and_then(|a| a.first().copied())
        .unwrap_or(g.arch_u64("attention.head_count_kv").unwrap_or(1) as i64)
        .max(1) as usize;
    let kv_dim = n_kv * hd;
    let n_swa = g.arch_u64("attention.sliding_window").unwrap_or(0) as usize;
    let pat = g.ints("inkling2_loop.attention.sliding_window_pattern");
    let pb_worst = 2048usize;
    let mut full = 0u64;
    let mut swa = 0u64;
    for il in 0..n_slot {
        let ip = if il < n_phys { il } else { start + (il - n_phys) % span };
        let is_swa = pat.as_ref().and_then(|a| a.get(ip)).map(|&v| v != 0).unwrap_or(false);
        if is_swa {
            swa += (max_ctx.min(n_swa + 16 + pb_worst) * kv_dim * 4) as u64;
        } else {
            full += 1;
        }
    }
    (full.max(1) * PAGE_TOKENS as u64 * kv_dim as u64 * 4, swa)
}

/// Available host RAM for f32/GTT KV caches, reserving a share of host RAM for the OS, weights and runtime.
/// Keeps a 6 GiB margin on >=30 GiB desktops, scaling down to 1 GiB on 8â€“16 GiB laptops so small-RAM machines
/// still get a usable host KV budget.
fn host_kv_budget_from(total_bytes: u64, available_bytes: u64) -> u64 {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_host_kv(total: u64, available: u64) -> u64;
        }
        crate::blood::checked(unsafe { raptor_host_kv(total_bytes, available_bytes) })
    }
    #[cfg(not(feature = "blood"))]
    {
        const GIB: u64 = 1 << 30;
        let reserve = if total_bytes > 0 {
            (total_bytes / 5).clamp(GIB, 6 * GIB)
        } else {
            GIB
        };
        available_bytes.saturating_sub(reserve)
    }
}

fn host_kv_budget() -> Option<u64> {
    let mem = raptor_sysfs::amdgpu::host_memory();
    (mem.available_bytes > 0).then(|| host_kv_budget_from(mem.total_bytes, mem.available_bytes))
}

/// Largest KV buffer a Vulkan executor may allocate: storage buffer ranges end at 4 GiB - 1, and the
/// page size is a whole number of bytes per page across all layers, so keep a little slack.
pub(super) const VK_MAX_KV_BYTES: u64 = (1u64 << 32) - 64 * 1024 * 1024;

/// Applies the 4 GiB Vulkan buffer limit to a KV pool of `n_pages` pages of `page_bytes` for a
/// `max_ctx`-token context: fewer pages, and a shorter context only when a single full context does
/// not fit. Returns `(n_pages, max_ctx)`.
#[cfg(test)]
pub(super) fn cap_kv_pages_for_vulkan(n_pages: usize, max_ctx: usize, page_bytes: u64) -> (usize, usize) {
    cap_kv_pages_for_vulkan_fixed(n_pages, max_ctx, page_bytes, 0)
}

/// As `cap_kv_pages_for_vulkan`, with `fixed_bytes` of the same buffer already taken (the SWA ring pool).
fn cap_kv_pages_for_vulkan_fixed(n_pages: usize, max_ctx: usize, page_bytes: u64, fixed_bytes: u64) -> (usize, usize) {
    cap_kv_pages(n_pages, max_ctx, page_bytes, fixed_bytes, VK_MAX_KV_BYTES)
}

fn cap_kv_pages(n_pages: usize, max_ctx: usize, page_bytes: u64, fixed_bytes: u64, limit: u64) -> (usize, usize) {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_kv_pages(requested: usize, context: &mut usize, bytes: u64, fixed: u64, limit: u64, width: usize) -> usize;
        }
        let mut ctx = max_ctx;
        let pages = crate::blood::checked(unsafe { raptor_kv_pages(n_pages, &mut ctx, page_bytes, fixed_bytes, limit, PAGE_TOKENS) });
        (pages, ctx)
    }
    #[cfg(not(feature = "blood"))]
    {
        let cap = (limit.saturating_sub(fixed_bytes) / page_bytes.max(1)) as usize;
        let mut max_ctx = max_ctx;
        let min_pages = |ctx: usize| ctx.div_ceil(PAGE_TOKENS) + 16;
        if cap < min_pages(max_ctx) {
            let fit_ctx = (cap.saturating_sub(16) * PAGE_TOKENS) / 256 * 256;
            max_ctx = fit_ctx.max(2048).min(max_ctx);
        }
        (n_pages.min(cap).max(min_pages(max_ctx)), max_ctx)
    }
}

/// KV budget: the free GPU memory at load (`placement_free_vram`) less the weights and a margin (512 MiB on an AMD APU).
fn vram_kv_budget(backend: BackendKind, free: Option<u64>, weight_bytes: u64) -> Option<u64> {
    let apu = if matches!(backend, BackendKind::Vulkan) {
        crate::selected_gpu_device()
            .ok()
            .flatten()
            .is_some_and(|d| crate::selected_amd_telemetry(&d).map_or(d.vendor_id == 0x1002 && d.integrated, |t| t.is_apu()))
    } else {
        raptor_sysfs::amdgpu::discover_amd_gpu().is_some_and(|d| d.telemetry().is_apu())
    };
    let margin = if apu { 512 << 20 } else { 768 << 20 };
    Some(free?.saturating_sub(weight_bytes).saturating_sub(margin))
}

#[cfg(test)]
mod placement_tests {
    use super::*;

    #[test]
    fn context_fit_keeps_minimum_and_accounts_for_fixed_storage() {
        for (budget, expected) in [
            (0, (144, 2048)),
            (144, (144, 2048)),
            (145, (145, 2048)),
            (160, (160, 2304)),
            (512, (512, 4096)),
        ] {
            assert_eq!(cap_kv_pages(512, 4096, 1024, 300, 300 + budget * 1024), expected);
        }
        assert_eq!(cap_kv_pages(512, 128, 1024, 300, 0), (24, 128));
        assert_eq!(geometry(vec![(3, 33), (2, 32)], true, 10, &[false, true]), (3840, 1280));
        assert_eq!(geometry(vec![(3, 33), (2, 32)], false, 10, &[]), (10432, 0));
    }

    #[test]
    fn offload_respects_the_order_and_layer_limit() {
        let sizes = [15, 2, 9, 0, 1];
        for limit in 0..=sizes.len() {
            for budget in 0..=32 {
                let expected = (0..=limit)
                    .find(|&n| 30u64.saturating_sub(sizes[..n].iter().sum()) <= budget)
                    .unwrap_or(limit);
                assert_eq!(expert_overflow(&sizes, 30, budget, limit), expected);
            }
        }
    }
}
