//! Immutable startup measurements, retained only for the lifetime of the engine.
use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Clone, Debug, Serialize)]
pub struct LoadProfile {
    pub id: u64,
    pub file_bytes: u64,
    pub total_ms: f64,
    pub open_ms: f64,
    pub plan_ms: f64,
    pub executor_ms: f64,
    pub layers: Vec<LayerLoad>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct LayerLoad {
    pub ms: f64,
    pub faults: Option<u64>,
    pub cpu_work: bool,
    pub upload: Option<Upload>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Upload {
    pub copy_ms: f64,
    pub wait_ms: f64,
    pub device_bytes: u64,
    pub host_bytes: u64,
}

impl LoadProfile {
    pub(super) fn record(
        start: Instant,
        opened: Instant,
        planned: Instant,
        built: Instant,
        file_bytes: u64,
        layers: Vec<LayerLoad>,
    ) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            file_bytes,
            total_ms: start.elapsed().as_secs_f64() * 1000.,
            open_ms: (opened - start).as_secs_f64() * 1000.,
            plan_ms: (planned - opened).as_secs_f64() * 1000.,
            executor_ms: (built - planned).as_secs_f64() * 1000.,
            layers,
        }
    }
}

// Process-wide, including worker threads and soft faults. These are not disk reads.
#[cfg(windows)]
pub fn page_faults() -> Option<u64> {
    use windows_sys::Win32::System::{
        ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
        Threading::GetCurrentProcess,
    };
    let mut info = PROCESS_MEMORY_COUNTERS::default();
    let size = std::mem::size_of_val(&info) as u32;
    // SAFETY: the current process pseudo-handle is valid and info has exactly size writable bytes.
    unsafe { (GetProcessMemoryInfo(GetCurrentProcess(), &mut info, size) != 0).then_some(info.PageFaultCount as u64) }
}

#[cfg(unix)]
pub fn page_faults() -> Option<u64> {
    let mut info = std::mem::MaybeUninit::uninit();
    // SAFETY: getrusage initializes the entire result on success.
    unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, info.as_mut_ptr()) != 0 {
            return None;
        }
        let r = info.assume_init();
        Some((r.ru_minflt as u64) + (r.ru_majflt as u64))
    }
}

#[cfg(not(any(windows, unix)))]
pub fn page_faults() -> Option<u64> {
    None
}

/// One scope per logical layer, including shared-weight visits and early continues.
pub(crate) struct LayerTimer<'a> {
    rows: &'a mut Vec<LayerLoad>,
    progress: &'a dyn Fn(usize, usize),
    total: usize,
    start: Instant,
    faults: Option<u64>,
    pub cpu_work: bool,
    #[cfg(feature = "vulkan")]
    upload: Option<ocak_vk::UploadScope>,
}

impl<'a> LayerTimer<'a> {
    pub fn begin(rows: &'a mut Vec<LayerLoad>, _vulkan: bool, total: usize, progress: &'a dyn Fn(usize, usize)) -> Self {
        if rows.is_empty() {
            progress(0, total);
        }
        Self {
            rows,
            progress,
            total,
            faults: page_faults(),
            start: Instant::now(),
            cpu_work: false,
            #[cfg(feature = "vulkan")]
            upload: _vulkan.then(ocak_vk::UploadScope::begin),
        }
    }
}

impl Drop for LayerTimer<'_> {
    fn drop(&mut self) {
        let ms = self.start.elapsed().as_secs_f64() * 1000.;
        let faults = self.faults.and_then(|before| page_faults()?.checked_sub(before));
        #[cfg(feature = "vulkan")]
        let upload = self.upload.as_ref().map(|scope| {
            let s = scope.stats();
            Upload {
                copy_ms: s.copy_ms,
                wait_ms: s.wait_ms,
                device_bytes: s.device_bytes,
                host_bytes: s.host_bytes,
            }
        });
        self.rows.push(LayerLoad {
            ms,
            faults,
            cpu_work: self.cpu_work,
            #[cfg(feature = "vulkan")]
            upload,
            #[cfg(not(feature = "vulkan"))]
            upload: None,
        });
        if !std::thread::panicking() {
            (self.progress)(self.rows.len(), self.total);
        }
    }
}

#[test]
fn layer_progress_counts_completed_layers() {
    let reports = std::cell::RefCell::new(Vec::new());
    let report = |done, total| reports.borrow_mut().push((done, total));
    let mut rows = Vec::new();
    for _ in 0..3 {
        let _timer = LayerTimer::begin(&mut rows, false, 3, &report);
    }
    assert_eq!(reports.into_inner(), [(0, 3), (1, 3), (2, 3), (3, 3)]);
}
