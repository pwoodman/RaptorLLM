//! Native transformer engine: llama/qwen2/qwen3/gemma3 dense and Qwen3-MoE GGUF models on Vulkan or CPU.
#[cfg(not(target_arch = "x86_64"))]
compile_error!("RaptorLLM requires an x86-64 target");
pub mod arch;
pub mod audio;
#[cfg(feature = "blood")]
mod blood;
pub mod canvas;
pub mod config;
pub mod cpu_exec;
pub mod delta_mla_exec;
#[cfg(feature = "vulkan")]
pub mod delta_mla_vk;
#[cfg(feature = "vulkan")]
pub mod dflash;
pub mod dory2_exec;
#[cfg(feature = "vulkan")]
pub mod dory2_vk;
mod draft_gate;
pub mod engine;
pub mod exec;
pub mod expert_cache;
pub mod fit;
#[cfg(feature = "vulkan")]
pub mod gpu_mem;
#[cfg(feature = "hip")]
pub mod hip_exec;
#[cfg(feature = "vulkan")]
pub mod inkling_exec;
#[cfg(feature = "hip")]
pub mod inkling_hip;
mod lookup;
pub mod mtp;
pub mod nemochonk_exec;
#[cfg(feature = "vulkan")]
pub mod nemochonk_vk;
pub mod nemotron_h_exec;
#[cfg(feature = "vulkan")]
pub mod nemotron_h_vk;
mod nn;
pub mod qwen4_exec;
#[cfg(feature = "hip")]
pub mod qwen4_hip;
#[cfg(feature = "vulkan")]
pub mod qwen4_vk;
pub mod raptor;
pub mod request;
mod safetensors;
pub mod sampler;
#[cfg(feature = "vulkan")]
mod seq_store;
pub mod stop;
pub mod stream;
#[cfg(feature = "vulkan")]
mod submit_pace;
pub mod swa_pool;
#[cfg(test)]
#[path = "../../../ci/model_fixtures.rs"]
mod test_fixtures;
pub mod vision;
pub mod vision_gemma;
#[cfg(feature = "vulkan")]
pub mod vision_gemma_vk;
pub mod vision_muse;
#[cfg(feature = "vulkan")]
pub mod vision_muse_vk;
#[cfg(feature = "vulkan")]
pub mod vision_vk;
#[cfg(feature = "vulkan")]
pub mod vk_exec;
pub mod xing_exec;
#[cfg(feature = "hip")]
pub mod xing_hip;
pub mod zaya_exec;
#[cfg(feature = "vulkan")]
pub mod zaya_vk;

/// Packaged RaptorLLM release, shared with the Windows installer and bundled Drive runtime.
pub fn release_version() -> &'static str {
    include_str!("../../../drive/version.txt").trim()
}

pub fn build_backends() -> &'static str {
    match (cfg!(feature = "vulkan"), cfg!(feature = "hip")) {
        (true, true) => "CPU, Vulkan, HIP",
        (true, false) => "CPU, Vulkan",
        (false, true) => "CPU, HIP",
        (false, false) => "CPU",
    }
}

pub use config::{is_native_arch, ModelConfig};
pub use engine::{
    ActiveSlot, BackendKind, DraftChoice, EngineOptions, FinishReason, GenRequest, GenResult, Generated, NativeEngine, PendingSlot,
    RequestControl, ThinkingCfg, Timings, TokenLogprob,
};
pub use exec::{EngineError, Executor, Out, SlotStep};
pub use sampler::{Sampler, SamplerParams};

/// Eligible GPU device summary (for `raptor hw` and the Web UI device switcher).
#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub subgroup_size: u32,
    pub vram_bytes: u64,
    pub discrete: bool,
    pub integrated: bool,
    pub vram_free: Option<u64>,
    pub pci_bdf: Option<[u32; 4]>,
}

#[cfg(feature = "vulkan")]
fn gpu_device_info(d: raptor_vk::VkDeviceInfo) -> GpuDeviceInfo {
    GpuDeviceInfo {
        index: d.index,
        name: d.name,
        vendor_id: d.vendor_id,
        subgroup_size: d.subgroup_size,
        vram_bytes: d.vram_bytes,
        discrete: d.discrete,
        integrated: d.integrated,
        vram_free: d.vram_free,
        pci_bdf: d.pci_bdf,
    }
}

/// Lists eligible Vulkan 1.3+ compute GPUs in 0-based selection order.
pub fn list_gpu_devices() -> Vec<GpuDeviceInfo> {
    #[cfg(feature = "vulkan")]
    {
        raptor_vk::VkContext::list_devices()
            .unwrap_or_default()
            .into_iter()
            .map(gpu_device_info)
            .collect()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        Vec::new()
    }
}

/// Resolves the current preference without replacing an invalid selector with automatic selection.
pub fn selected_gpu_device() -> Result<Option<GpuDeviceInfo>, String> {
    #[cfg(feature = "vulkan")]
    {
        let devices = raptor_vk::VkContext::list_devices().map_err(|e| e.to_string())?;
        let selector = preferred_gpu();
        if devices.is_empty() && selector.is_none() {
            return Ok(None);
        }
        let index = raptor_vk::VkContext::resolve_device_index(&devices, selector.as_deref()).map_err(|e| e.to_string())?;
        Ok(devices.into_iter().nth(index).map(gpu_device_info))
    }
    #[cfg(not(feature = "vulkan"))]
    {
        if preferred_gpu().is_some() {
            Err("Vulkan backend not enabled".into())
        } else {
            Ok(None)
        }
    }
}

/// AMD telemetry only when the selected Vulkan device has a unique PCI match.
pub fn selected_amd_telemetry(device: &GpuDeviceInfo) -> Option<raptor_sysfs::amdgpu::GpuTelemetry> {
    if device.vendor_id != 0x1002 {
        return None;
    }
    raptor_sysfs::amdgpu::discover_amd_gpu_by_pci(device.pci_bdf?)
        .map(|d| d.telemetry())
        .filter(|t| t.vram_total_bytes > 0)
}

#[cfg(all(test, feature = "vulkan"))]
mod device_identity_tests {
    use super::*;

    fn device(index: usize, name: &str, vendor_id: u32, integrated: bool) -> GpuDeviceInfo {
        GpuDeviceInfo {
            index,
            name: name.into(),
            vendor_id,
            subgroup_size: 32,
            vram_bytes: 8 << 30,
            discrete: !integrated,
            integrated,
            vram_free: None,
            pci_bdf: None,
        }
    }

    #[test]
    fn selected_identity_respects_selector_and_missing_pci() {
        let devices = [device(0, "AMD APU", 0x1002, true), device(1, "NVIDIA GPU", 0x10de, false)];
        assert_eq!(resolve_gpu_index(&devices, Some("0")).unwrap(), 0);
        assert_eq!(resolve_gpu_index(&devices, Some("nvidia")).unwrap(), 1);
        assert!(resolve_gpu_index(&devices, Some("missing")).is_err());
        assert!(selected_amd_telemetry(&devices[0]).is_none());
        assert!(selected_amd_telemetry(&devices[1]).is_none());
    }
}

/// Returns the active GPU selector (`None` = automatic).
pub fn preferred_gpu() -> Option<String> {
    #[cfg(feature = "vulkan")]
    {
        raptor_vk::preferred_gpu()
    }
    #[cfg(all(not(feature = "vulkan"), feature = "hip"))]
    {
        raptor_hip::preferred_gpu()
    }
    #[cfg(not(any(feature = "vulkan", feature = "hip")))]
    {
        std::env::var("RAPTOR_GPU")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    }
}

/// Validates a HIP selector without changing the active GPU preference.
pub fn validate_hip_selector(selector: Option<&str>) -> Result<(), String> {
    #[cfg(feature = "hip")]
    {
        raptor_hip::validate_gpu_selector(selector).map_err(|e| e.to_string())
    }
    #[cfg(not(feature = "hip"))]
    {
        let _ = selector;
        Err("HIP backend not enabled".into())
    }
}

/// Sets the process-wide preferred GPU for subsequent Vulkan and HIP context creations.
pub fn set_preferred_gpu(selector: Option<String>) {
    #[cfg(feature = "vulkan")]
    raptor_vk::set_preferred_gpu(selector.clone());
    #[cfg(feature = "hip")]
    raptor_hip::set_preferred_gpu(selector);
    #[cfg(not(any(feature = "vulkan", feature = "hip")))]
    let _ = selector;
}

/// Validates `selector` (`None` = auto) against `devices` and returns the matching index.
pub fn resolve_gpu_index(devices: &[GpuDeviceInfo], selector: Option<&str>) -> Result<usize, String> {
    #[cfg(feature = "vulkan")]
    {
        let vk_devs: Vec<raptor_vk::VkDeviceInfo> = devices
            .iter()
            .map(|d| raptor_vk::VkDeviceInfo {
                index: d.index,
                name: d.name.clone(),
                vendor_id: d.vendor_id,
                subgroup_size: d.subgroup_size,
                vram_bytes: d.vram_bytes,
                vram_free: d.vram_free,
                discrete: d.discrete,
                integrated: d.integrated,
                pci_bdf: d.pci_bdf,
            })
            .collect();
        raptor_vk::VkContext::resolve_device_index(&vk_devs, selector).map_err(|e| e.to_string())
    }
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (devices, selector);
        Err("Vulkan backend not enabled".into())
    }
}

/// Whether the GPU that will be used is an AMD integrated one. An AMD iGPU next to the discrete GPU in use does not count.
pub fn amd_apu_selected() -> bool {
    #[cfg(feature = "vulkan")]
    {
        type Cached = Option<(Option<String>, bool)>;
        static LAST: std::sync::Mutex<Cached> = std::sync::Mutex::new(None);
        let want = preferred_gpu();
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, r)) = last.as_ref().filter(|(w, _)| *w == want) {
            return *r;
        }
        let devs = list_gpu_devices();
        let r = resolve_gpu_index(&devs, want.as_deref())
            .ok()
            .and_then(|i| devs.iter().find(|d| d.index == i))
            .is_some_and(|d| d.integrated && d.vendor_id == 0x1002);
        *last = Some((want, r));
        r
    }
    #[cfg(not(feature = "vulkan"))]
    {
        false
    }
}

/// Keep 8-bit keys and rotated 4-bit values on AMD APUs with at most 16 GiB of RAM.
/// Small models with outlier-heavy keys can be sensitive to 4-bit keys. Call before
/// creating a Vulkan context or planning KV memory.
pub fn configure_apu_defaults() {
    #[cfg(feature = "vulkan")]
    {
        let ram = raptor_sysfs::amdgpu::host_memory().total_bytes;
        if ram > 0 && ram <= (16u64 << 30) && amd_apu_selected() {
            raptor_vk::set_default_kv_mode(raptor_vk::KvMode::HK8V4);
        }
    }
}

/// GPU tests load whole models; run concurrently on one card they thrash VRAM and can wedge the
/// amdgpu driver (threads stuck on buffer-object locks), so they take this lock.
#[cfg(test)]
pub(crate) static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Prefill chunk (tokens) of the Qwen4 Vulkan executor for a GPU with `vram_bytes` of device-local
/// memory: 2048 on 14+ GiB GPUs (fills grouped MoE BN=64 tiles for ~+7.6% prefill on 16 GB cards),
/// 1024 on <=12 GiB GPUs (avoids spending +416 MiB scratch at the expense of expert caches / max_ctx).
/// `RAPTOR_QWEN4_PB` (clamped to 256..=3072) overrides it.
pub(crate) fn qwen4_vk_batch_for(vram_bytes: u64) -> usize {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_prefill_rows(memory: u64, requested: usize, explicit: bool) -> usize;
        }
        let n = std::env::var("RAPTOR_QWEN4_PB").ok().and_then(|s| s.parse::<usize>().ok());
        blood::checked(unsafe { raptor_prefill_rows(vram_bytes, n.unwrap_or(0), n.is_some()) })
    }
    #[cfg(not(feature = "blood"))]
    {
        if let Ok(v) = std::env::var("RAPTOR_QWEN4_PB") {
            if let Ok(n) = v.parse::<usize>() {
                return n.clamp(256, 3072);
            }
        }
        if vram_bytes >= (14u64 << 30) {
            2048
        } else {
            1024
        }
    }
}

/// Prefill chunk (tokens) of the Qwen4 Vulkan executor, shared with the engine's VRAM planning.
/// Sized, like the executor's own choice, from the selected Vulkan device's device-local heap.
pub(crate) fn qwen4_vk_batch() -> usize {
    #[cfg(feature = "vulkan")]
    let vram = raptor_vk::VkContext::list_devices().ok().and_then(|devs| {
        devs.get(raptor_vk::VkContext::selected_device_index(&devs).ok()?)
            .map(|d| d.vram_bytes)
    });
    #[cfg(not(feature = "vulkan"))]
    let vram: Option<u64> = None;
    qwen4_vk_batch_for(vram.unwrap_or(0))
}

/// Shared admission policy for desktop and API requests.
pub fn batch_prefill_chunk(native: usize, cap: Option<usize>) -> usize {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_batch_chunk(native: usize, cap: usize) -> usize;
        }
        blood::checked(unsafe { raptor_batch_chunk(native, cap.unwrap_or(native)) })
    }
    #[cfg(not(feature = "blood"))]
    {
        cap.map_or(native, |c| c.clamp(1, native)).min(64)
    }
}
pub fn batch_admit(remaining: usize, budget: usize, elapsed: std::time::Duration) -> bool {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_admit(remaining: usize, budget: usize, elapsed_ms: u64) -> bool;
        }
        blood::checked(unsafe { raptor_admit(remaining, budget, elapsed.as_millis().try_into().unwrap_or(u64::MAX)) })
    }
    #[cfg(not(feature = "blood"))]
    {
        remaining > 0 && remaining <= budget && elapsed < std::time::Duration::from_millis(50)
    }
}
