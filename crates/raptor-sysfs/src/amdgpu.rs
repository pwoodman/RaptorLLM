//! Native hardware snapshots for diagnostics and load admission.
//! Filesystem probes have no device side effects. Missing counters remain
//! unavailable so the UI can distinguish a missing measurement from zero.
use serde::Serialize;
use std::{
    cmp::Reverse,
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Copy, Clone, Serialize, Default)]
pub struct HostMemory {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct CpuInfo {
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub logical_cpus: usize,
}

pub fn cpu_info() -> CpuInfo {
    let mut info = CpuInfo {
        logical_cpus: std::thread::available_parallelism().map_or(1, usize::from),
        avx2: false,
        fma: false,
        f16c: false,
    };
    #[cfg(target_arch = "x86_64")]
    {
        info.avx2 = is_x86_feature_detected!("avx2");
        info.fma = is_x86_feature_detected!("fma");
        info.f16c = is_x86_feature_detected!("f16c");
    }
    info
}

#[cfg(windows)]
pub fn host_memory() -> HostMemory {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut reading = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // The Win32 API writes a sized caller-owned buffer before returning.
    if unsafe { GlobalMemoryStatusEx(&mut reading) } != 0 {
        HostMemory {
            total_bytes: reading.ullTotalPhys,
            available_bytes: reading.ullAvailPhys,
        }
    } else {
        HostMemory::default()
    }
}

#[cfg(not(windows))]
pub fn host_memory() -> HostMemory {
    fs::read_to_string("/proc/meminfo")
        .as_deref()
        .map(parse_meminfo)
        .unwrap_or_default()
}

#[cfg(feature = "blood")]
pub fn parse_meminfo(text: &str) -> HostMemory {
    unsafe extern "C" {
        fn raptor_host_memory(p: *const u8, n: usize, available: *mut u64) -> u64;
    }
    let mut available_bytes = 0;
    let total_bytes = raptor_blood::checked(unsafe { raptor_host_memory(text.as_ptr(), text.len(), &mut available_bytes) });
    HostMemory {
        total_bytes,
        available_bytes,
    }
}

#[cfg(not(feature = "blood"))]
pub fn parse_meminfo(text: &str) -> HostMemory {
    let counter = |name: &str| {
        text.lines()
            .rev()
            .find_map(|line| {
                let value = line.trim_start().strip_prefix(name)?.split_whitespace().next()?;
                Some(value.parse::<u64>().ok()?.saturating_mul(1024))
            })
            .unwrap_or_default()
    };
    let total_bytes = counter("MemTotal:");
    let base = counter("MemAvailable:");
    let extra = if base == 0 {
        0
    } else {
        counter("GPUReclaim:").min(total_bytes.saturating_sub(base))
    };
    HostMemory {
        total_bytes,
        available_bytes: base + extra,
    }
}

fn children(path: impl AsRef<Path>) -> impl Iterator<Item = PathBuf> {
    fs::read_dir(path).into_iter().flatten().filter_map(Result::ok).map(|e| e.path())
}

fn value(dir: &Path, key: &str) -> Option<String> {
    fs::read_to_string(dir.join(key)).ok().map(|s| s.trim().to_owned())
}

fn number(dir: &Path, key: &str) -> Option<u64> {
    value(dir, key)?.parse().ok()
}

pub fn physical_cores() -> Option<usize> {
    let groups = children("/sys/devices/system/cpu")
        .filter_map(|cpu| value(&cpu, "topology/thread_siblings_list"))
        .filter(|group| !group.is_empty())
        .collect::<std::collections::BTreeSet<_>>();
    std::num::NonZeroUsize::new(groups.len()).map(usize::from)
}

pub fn on_battery_in(root: &Path) -> bool {
    children(root).any(|item| {
        let matches = |key, expected| value(&item, key).is_some_and(|v| v.eq_ignore_ascii_case(expected));
        matches("status", "Discharging")
            && (matches("type", "Battery") || item.file_name().is_some_and(|s| s.to_string_lossy().starts_with("BAT")))
    })
}

pub fn on_battery() -> bool {
    cfg!(target_os = "linux") && on_battery_in(Path::new("/sys/class/power_supply"))
}

#[derive(Debug, Serialize, Clone)]
pub struct GpuDevice {
    pub card: String,
    pub device_path: PathBuf,
    pub vendor_id: u32,
    pub device_id: u32,
    pub hwmon_path: Option<PathBuf>,
}

const DRM: &str = "/sys/class/drm";

fn cards(root: &Path) -> impl Iterator<Item = (u64, GpuDevice)> + '_ {
    children(root).filter_map(|path| {
        let card = path.file_name()?.to_str()?.to_owned();
        let digits = card.strip_prefix("card")?;
        if !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let ordinal = digits.parse().ok()?;
        let device = path.join("device");
        let id = |field| {
            let raw = value(&device, field)?;
            u32::from_str_radix(raw.strip_prefix("0x").unwrap_or(&raw), 16).ok()
        };
        let vendor_id = id("vendor")?;
        if vendor_id != 0x1002 {
            return None;
        }
        let device_id = id("device").unwrap_or_default();
        let hwmon_path = children(device.join("hwmon")).min();
        Some((
            ordinal,
            GpuDevice {
                card,
                device_path: device,
                vendor_id,
                device_id,
                hwmon_path,
            },
        ))
    })
}

pub fn discover_amd_gpu() -> Option<GpuDevice> {
    discover_amd_gpu_in(Path::new(DRM))
}

pub fn discover_amd_gpu_in(root: &Path) -> Option<GpuDevice> {
    cards(root)
        .filter_map(|(index, card)| {
            let capacity = number(&card.device_path, "mem_info_vram_total")?;
            Some(((capacity, Reverse(index)), card))
        })
        .max_by_key(|(rank, _)| *rank)
        .map(|(_, card)| card)
}

pub fn discover_amd_gpu_by_pci(bdf: [u32; 4]) -> Option<GpuDevice> {
    discover_amd_gpu_by_pci_in(Path::new(DRM), bdf)
}

fn discover_amd_gpu_by_pci_in(root: &Path, [domain, bus, slot, function]: [u32; 4]) -> Option<GpuDevice> {
    let address = format!("{domain:04x}:{bus:02x}:{slot:02x}.{function:x}");
    let mut devices = cards(root).filter_map(|(_, card)| {
        let pci = card.device_path.canonicalize().ok()?;
        (pci.file_name()?.to_str()? == address).then_some(card)
    });
    let single = devices.next()?;
    devices.next().is_none().then_some(single)
}

#[derive(Clone, Copy, Debug, Serialize, Default)]
pub struct GpuTelemetry {
    pub vram_total_bytes: u64,
    pub vram_used_bytes: u64,
    pub gtt_total_bytes: u64,
    pub gtt_used_bytes: u64,
    pub gpu_busy_percent: u8,
    pub core_available: bool,
    pub memory_busy_percent: Option<u8>,
    pub power_cap_watts: Option<f64>,
    pub power_watts: f64,
    pub temp_celsius: f64,
}

impl GpuDevice {
    pub fn telemetry(&self) -> GpuTelemetry {
        let read = |name| number(&self.device_path, name);
        let sensor = |name| {
            value(self.hwmon_path.as_ref()?, name)?
                .parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
        };
        let busy = |name| read(name).map(|n| n.min(100) as u8);
        let utilization = busy("gpu_busy_percent");
        GpuTelemetry {
            vram_total_bytes: read("mem_info_vram_total").unwrap_or_default(),
            vram_used_bytes: read("mem_info_vram_used").unwrap_or_default(),
            gtt_total_bytes: read("mem_info_gtt_total").unwrap_or_default(),
            gtt_used_bytes: read("mem_info_gtt_used").unwrap_or_default(),
            gpu_busy_percent: utilization.unwrap_or_default(),
            core_available: utilization.is_some(),
            memory_busy_percent: busy("mem_busy_percent"),
            power_cap_watts: sensor("power1_cap").map(|u| u * 1e-6),
            power_watts: sensor("power1_average").or_else(|| sensor("power1_input")).unwrap_or_default() * 1e-6,
            temp_celsius: sensor("temp1_input").unwrap_or_default() * 1e-3,
        }
    }
}

#[repr(C)]
#[derive(Default)]
struct MemoryView {
    total: u64,
    used: u64,
    free: u64,
    unified: bool,
}

fn device_mode() -> Option<bool> {
    static MODE: std::sync::LazyLock<Option<bool>> = std::sync::LazyLock::new(|| {
        let mode = std::env::var("RAPTOR_GPU_KIND").ok()?.to_ascii_lowercase();
        match mode.as_str() {
            "integrated" | "apu" => Some(true),
            "dgpu" | "discrete" => Some(false),
            _ => None,
        }
    });
    *MODE
}

impl GpuTelemetry {
    #[cfg(feature = "blood")]
    fn memory(&self, forced: Option<bool>, host: u64) -> MemoryView {
        unsafe extern "C" {
            fn raptor_gpu_memory(local: u64, allocated: u64, aperture: u64, shared: u64, host: u64, mode: u8, view: *mut MemoryView);
        }
        let mut view = MemoryView::default();
        let mode = match forced {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        };
        unsafe {
            raptor_gpu_memory(
                self.vram_total_bytes,
                self.vram_used_bytes,
                self.gtt_total_bytes,
                self.gtt_used_bytes,
                host,
                mode,
                &mut view,
            )
        }
        raptor_blood::check_trap();
        view
    }

    #[cfg(not(feature = "blood"))]
    fn memory(&self, forced: Option<bool>, host: u64) -> MemoryView {
        let local = self.vram_total_bytes;
        let mut reading = MemoryView {
            total: local,
            used: self.vram_used_bytes,
            free: local.saturating_sub(self.vram_used_bytes),
            unified: false,
        };
        let detected = local <= (2 << 30) && self.gtt_total_bytes > local;
        if local != 0 && forced.unwrap_or(detected) {
            reading.unified = true;
            reading.total = reading.total.saturating_add(self.gtt_total_bytes);
            reading.used = reading.used.saturating_add(self.gtt_used_bytes);
            reading.free = reading
                .free
                .saturating_add(self.gtt_total_bytes.saturating_sub(self.gtt_used_bytes));
            if host != 0 {
                reading.free = reading.free.min(host);
            }
        }
        reading
    }

    pub fn is_apu_with(&self, forced: Option<bool>) -> bool {
        self.memory(forced, 0).unified
    }

    pub fn is_apu(&self) -> bool {
        self.is_apu_with(device_mode())
    }

    pub fn effective_total_bytes(&self) -> u64 {
        self.memory(device_mode(), 0).total
    }

    pub fn effective_used_bytes(&self) -> u64 {
        self.memory(device_mode(), 0).used
    }

    pub fn effective_free_bytes_with_host(&self, host_available_bytes: u64) -> u64 {
        self.memory(device_mode(), host_available_bytes).free
    }

    pub fn effective_free_bytes(&self) -> u64 {
        let view = self.memory(device_mode(), 0);
        if view.unified {
            self.effective_free_bytes_with_host(host_memory().available_bytes)
        } else {
            view.free
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_pressure_is_conservative_on_partial_readings() {
        let report = parse_meminfo("MemTotal: 12 kB\nMemAvailable: 5 kB\nGPUReclaim: 100 kB\n");
        assert_eq!((report.total_bytes, report.available_bytes), (12288, 12288));
        assert_eq!(parse_meminfo("GPUReclaim: 80 kB").available_bytes, 0);
        assert_eq!(parse_meminfo("MemTotal: bad\nMemAvailable: 7 kB").available_bytes, 7168);
        let card = GpuTelemetry {
            vram_total_bytes: 100,
            vram_used_bytes: 45,
            gtt_total_bytes: 300,
            gtt_used_bytes: 20,
            ..Default::default()
        };
        let shared = card.memory(None, 200);
        assert_eq!((shared.total, shared.used, shared.free), (400, 65, 200));
        assert_eq!(card.memory(Some(false), 5).free, 55);
        assert!(!GpuTelemetry::default().is_apu_with(Some(true)));
        assert!(!GpuTelemetry {
            vram_total_bytes: 4 << 30,
            gtt_total_bytes: 8 << 30,
            ..Default::default()
        }
        .is_apu_with(None));
    }

    #[test]
    fn card_ranking_and_missing_sensors() {
        let root = tempfile::tempdir().unwrap();
        for (name, vendor, total) in [
            ("card10", "1002", 80),
            ("card2", "0x1002", 80),
            ("card1", "1002", 20),
            ("card3-HDMI", "1002", 120),
            ("card0", "8086", 200),
        ] {
            let device = root.path().join(name).join("device");
            fs::create_dir_all(&device).unwrap();
            fs::write(device.join("vendor"), vendor).unwrap();
            fs::write(device.join("mem_info_vram_total"), total.to_string()).unwrap();
        }
        let card = discover_amd_gpu_in(root.path()).unwrap();
        assert_eq!(card.card, "card2");
        assert!(!card.telemetry().core_available);
        let dir = card.device_path.join("hwmon/hwmon2");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("power1_input"), "43000000").unwrap();
        fs::write(dir.join("temp1_input"), "51000").unwrap();
        fs::write(card.device_path.join("gpu_busy_percent"), "112").unwrap();
        let t = discover_amd_gpu_in(root.path()).unwrap().telemetry();
        assert_eq!((t.power_watts, t.temp_celsius), (43., 51.));
        assert!(t.core_available && t.memory_busy_percent.is_none());
        assert_eq!(t.gpu_busy_percent, 100);
    }

    #[test]
    fn battery_discovery_uses_type_or_kernel_name() {
        let root = tempfile::tempdir().unwrap();
        let battery = root.path().join("power");
        fs::create_dir(&battery).unwrap();
        fs::write(battery.join("status"), "Discharging").unwrap();
        assert!(!on_battery_in(root.path()));
        fs::write(battery.join("type"), "battery").unwrap();
        assert!(on_battery_in(root.path()));
        fs::write(battery.join("status"), "Full").unwrap();
        assert!(!on_battery_in(root.path()));
    }

    #[cfg(unix)]
    #[test]
    fn pci_address_rejects_ambiguous_assignments() {
        let temp = tempfile::tempdir().unwrap();
        let pci = temp.path().join("0000:05:01.0");
        fs::create_dir(&pci).unwrap();
        fs::write(pci.join("vendor"), "0x1002").unwrap();
        for index in 0..2 {
            let folder = temp.path().join(format!("card{index}"));
            fs::create_dir(&folder).unwrap();
            std::os::unix::fs::symlink(&pci, folder.join("device")).unwrap();
            let found = discover_amd_gpu_by_pci_in(temp.path(), [0, 5, 1, 0]);
            assert_eq!(found.is_some(), index == 0);
        }
    }
}
