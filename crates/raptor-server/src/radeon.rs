//! Read-only AMD Display Library measurements on Windows. Keep driver initialization
//! and queries off the HTTP and inference workers. The library may be absent.
use libloading::os::windows::Library;
use raptor_sysfs::GpuTelemetry;
use std::ffi::c_void;
use std::sync::{mpsc, Mutex, OnceLock};
use std::time::{Duration, Instant};

type Context = *mut c_void;
type Query = unsafe extern "C" fn(Context, i32, *mut i32) -> i32;
type QueryLog = unsafe extern "C" fn(Context, i32, *mut PowerLog) -> i32;
type Create = unsafe extern "C" fn(unsafe extern "system" fn(i32) -> *mut c_void, i32, *mut Context) -> i32;
type Destroy = unsafe extern "C" fn(Context) -> i32;

#[repr(C)]
struct PowerLog {
    size: i32,
    // ADLPMLogDataOutput in AMD's ADL SDK, pairs of supported flag and sensor value.
    sensors: [[i32; 2]; 256],
}

#[link(name = "msvcrt")]
extern "C" {
    fn malloc(bytes: usize) -> *mut c_void;
}
unsafe extern "system" fn allocate(bytes: i32) -> *mut c_void {
    unsafe { malloc(bytes.max(0) as usize) }
}

static SAMPLE: Mutex<Option<(Instant, GpuTelemetry)>> = Mutex::new(None);
static POLL: OnceLock<mpsc::SyncSender<u64>> = OnceLock::new();

pub fn sample(devices: &[raptor_engine::GpuDeviceInfo]) -> Option<GpuTelemetry> {
    let selected = raptor_engine::resolve_gpu_index(devices, raptor_engine::preferred_gpu().as_deref()).ok()?;
    let mut amd = devices.iter().filter(|d| d.vendor_id == 0x1002);
    let d = amd.next()?;
    // Avoid mixing counters between adapters when ADL and Vulkan enumeration differ.
    if d.index != selected || !d.discrete || amd.next().is_some() {
        return None;
    }
    let tx = POLL.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(1);
        let _ = std::thread::Builder::new().name("radeon-sensors".into()).spawn(move || {
            run(rx);
        });
        tx
    });
    let _ = tx.try_send(d.vram_bytes);
    SAMPLE
        .lock()
        .ok()?
        .filter(|(at, _)| at.elapsed() < Duration::from_secs(10))
        .map(|(_, data)| data)
}

fn run(rx: mpsc::Receiver<u64>) -> Option<()> {
    // SAFETY: load only from System32. The symbols use the ADL2 C ABI. All calls,
    // including destruction, happen on this thread before unloading the DLL.
    unsafe {
        let lib = Library::load_with_flags("atiadlxx.dll", 0x800 /* LOAD_LIBRARY_SEARCH_SYSTEM32 */).ok()?;
        let create = lib.get::<Create>(b"ADL2_Main_Control_Create").ok()?;
        let destroy = lib.get::<Destroy>(b"ADL2_Main_Control_Destroy").ok()?;
        let count = lib
            .get::<unsafe extern "C" fn(Context, *mut i32) -> i32>(b"ADL2_Adapter_NumberOfAdapters_Get")
            .ok()?;
        let active = lib.get::<Query>(b"ADL2_Adapter_Active_Get").ok()?;
        let used = lib.get::<Query>(b"ADL2_Adapter_DedicatedVRAMUsage_Get").ok()?;
        let log = lib.get::<QueryLog>(b"ADL2_New_QueryPMLogData_Get").ok()?;
        let mut ctx = std::ptr::null_mut();
        if create(allocate, 1, &mut ctx) != 0 || ctx.is_null() {
            return None;
        }
        let mut n = 0;
        if count(ctx, &mut n) == 0 {
            let index = (0..n).find(|&i| {
                let mut connected = 0;
                active(ctx, i, &mut connected) == 0 && connected != 0
            });
            if let Some(index) = index {
                for capacity in rx {
                    let mut data = PowerLog {
                        size: std::mem::size_of::<PowerLog>() as i32,
                        sensors: [[0; 2]; 256],
                    };
                    let mut mib = 0;
                    let have_usage = used(ctx, index, &mut mib) == 0 && mib >= 0;
                    let have_log = log(ctx, index, &mut data) == 0;
                    let read = |id: usize| {
                        let [supported, value] = data.sensors[id];
                        (have_log && supported != 0 && value >= 0).then_some(value)
                    };
                    // Sensor identifiers from ADL_PMLOG_SENSORS in adl_defines.h.
                    let sample = GpuTelemetry {
                        vram_total_bytes: if have_usage { capacity } else { 0 },
                        vram_used_bytes: (mib.max(0) as u64) << 20,
                        core_available: read(19).is_some(),
                        gpu_busy_percent: read(19).unwrap_or(0).min(100) as u8,
                        memory_busy_percent: read(20).map(|v| v.min(100) as u8),
                        temp_celsius: read(27).or_else(|| read(8)).unwrap_or(0) as f64,
                        power_watts: read(73).or_else(|| read(23)).unwrap_or(0) as f64,
                        power_cap_watts: read(49).filter(|&v| v > 0).map(f64::from),
                        ..GpuTelemetry::default()
                    };
                    *SAMPLE.lock().unwrap() = Some((Instant::now(), sample));
                }
            }
        }
        destroy(ctx);
    }
    Some(())
}
