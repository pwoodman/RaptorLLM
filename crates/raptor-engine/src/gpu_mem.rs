//! Free GPU memory of the device raptor actually runs on, for placement decisions.
//!
//! amdgpu's sysfs is the most precise source (it counts every process and, on an APU, GTT too), but it describes an AMD
//! card: with an NVIDIA or Intel GPU selected next to an amdgpu (often integrated) one it would describe the wrong
//! device. Every other GPU gets the driver's own `VK_EXT_memory_budget` figure.

use raptor_sysfs::amdgpu::GpuTelemetry;
use raptor_vk::VkContext;

const AMD: u32 = 0x1002;

/// Load-planning estimate; a heap-based result is not a live free-memory measurement.
pub(crate) fn selected_placement_estimate(device: &crate::GpuDeviceInfo, telemetry: Option<GpuTelemetry>) -> u64 {
    if let Some(t) = telemetry {
        return t.effective_free_bytes();
    }
    let host = if device.discrete {
        0
    } else {
        raptor_sysfs::amdgpu::host_memory().available_bytes
    };
    selected_placement_estimate_with_host(device, host)
}

fn selected_placement_estimate_with_host(device: &crate::GpuDeviceInfo, host_available: u64) -> u64 {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_placement_budget(total: u64, free: u64, known: bool, host: u64) -> u64;
        }
        crate::blood::checked(unsafe {
            raptor_placement_budget(
                device.vram_bytes,
                device.vram_free.unwrap_or(0),
                device.vram_free.is_some(),
                if device.discrete { 0 } else { host_available },
            )
        })
    }
    #[cfg(not(feature = "blood"))]
    {
        let free = device.vram_free.unwrap_or_else(|| device.vram_bytes.saturating_sub(768 << 20));
        if !device.discrete && host_available > 0 {
            free.min(host_available)
        } else {
            free
        }
    }
}

/// amdgpu telemetry only for the physical device used by `ctx`.
pub fn amd_telemetry(ctx: &VkContext) -> Option<GpuTelemetry> {
    if ctx.vendor_id() != AMD {
        return None;
    }
    raptor_sysfs::amdgpu::discover_amd_gpu_by_pci(ctx.pci_bdf()?)
        .map(|d| d.telemetry())
        .filter(|t| t.vram_total_bytes > 0)
}

/// Free GPU-usable memory now: the amdgpu figure on AMD (VRAM + GTT clamped by available RAM on an APU), otherwise the
/// driver's memory budget (clamped by available RAM on an integrated GPU, whose heap is system RAM). `None` when neither
/// is known.
pub fn free_vram(ctx: &VkContext) -> Option<u64> {
    if let Some(t) = amd_telemetry(ctx) {
        return Some(t.effective_free_bytes());
    }
    let f = ctx.vram_free()?;
    Some(if ctx.is_integrated() { clamp_to_host(f) } else { f })
}

/// Whether the GPU's memory is system RAM (an AMD APU by the sysfs heuristic, or any integrated GPU).
pub fn is_uma(ctx: &VkContext) -> bool {
    amd_telemetry(ctx).map_or_else(|| ctx.is_integrated(), |t| t.is_apu())
}

/// `bytes` clamped by the host's available RAM, when known.
pub fn clamp_to_host(bytes: u64) -> u64 {
    match raptor_sysfs::amdgpu::host_memory().available_bytes {
        0 => bytes,
        a => bytes.min(a),
    }
}

/// Whether keeping `bytes` more of parked conversations in host memory leaves enough RAM free (`RAPTOR_PARK_RESERVE_MB`,
/// default 2048); true when the available RAM is unknown.
pub(crate) fn host_has_room(bytes: u64) -> bool {
    let mb = std::env::var("RAPTOR_PARK_RESERVE_MB").ok().and_then(|v| v.parse::<u64>().ok());
    let want = bytes + (mb.unwrap_or(2048) << 20);
    clamp_to_host(want) == want
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_discrete_unknown_budget_is_clamped_to_host() {
        let device = crate::GpuDeviceInfo {
            index: 0,
            name: "unclassified".into(),
            vendor_id: 0,
            subgroup_size: 32,
            vram_bytes: 8 << 30,
            discrete: false,
            integrated: false,
            vram_free: None,
            pci_bdf: None,
        };
        assert_eq!(selected_placement_estimate_with_host(&device, 1 << 30), 1 << 30);
        assert_eq!(selected_placement_estimate_with_host(&device, 0), (8 << 30) - (768 << 20));
        let live = crate::GpuDeviceInfo {
            vram_free: Some(4 << 30),
            ..device.clone()
        };
        assert_eq!(selected_placement_estimate_with_host(&live, 1 << 30), 1 << 30);
        let discrete = crate::GpuDeviceInfo { discrete: true, ..device };
        assert_eq!(selected_placement_estimate_with_host(&discrete, 1 << 30), (8 << 30) - (768 << 20));
    }
}
