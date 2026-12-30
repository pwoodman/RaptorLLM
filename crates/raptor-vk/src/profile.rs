//! Per-kernel GPU timing (`RAPTOR_GPU_PROFILE=1`).
use std::sync::Mutex;

/// Accumulated per-pipeline GPU time (name -> (dispatches, ns)) when profiling.
pub(crate) static GPU_PROF: Mutex<Option<std::collections::HashMap<&'static str, (u64, f64)>>> = Mutex::new(None);

/// Timestamp queries per recording (2 per timed dispatch); later dispatches go untimed.
pub(crate) const PROF_QUERIES: u32 = 16384;

/// Per-pipeline GPU time table accumulated since the last call, then reset (None unless
/// RAPTOR_GPU_PROFILE is set and something was recorded).
pub fn take_gpu_profile_report() -> Option<String> {
    let prof = GPU_PROF.lock().ok()?.take()?;
    if prof.is_empty() {
        return None;
    }
    let mut rows: Vec<_> = prof.iter().map(|(k, v)| (*k, *v)).collect();
    rows.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
    let total: f64 = rows.iter().map(|r| r.1 .1).sum();
    let mut s = format!("raptor GPU profile (dispatches serialized), total {:.1} ms\n", total / 1e6);
    s += &format!("{:<40} {:>9} {:>10} {:>6} {:>9}\n", "pipeline", "calls", "ms", "%", "us/call");
    for (name, (n, ns)) in rows {
        s += &format!(
            "{:<40} {:>9} {:>10.2} {:>6.1} {:>9.1}\n",
            name,
            n,
            ns / 1e6,
            100.0 * ns / total,
            ns / 1e3 / n as f64
        );
    }
    Some(s)
}

/// Profile row key of a dispatch: the pipeline name, or with `RAPTOR_GPU_PROFILE=grid` the name
/// plus its workgroup grid (separates e.g. the matmul shapes behind one pipeline).
pub(crate) fn profile_key(name: &'static str, gx: u32, gy: u32, gz: u32) -> &'static str {
    static GRID: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*GRID.get_or_init(|| std::env::var("RAPTOR_GPU_PROFILE").is_ok_and(|v| v == "grid")) {
        return name;
    }
    type Keys = std::collections::HashMap<(&'static str, u32, u32, u32), &'static str>;
    static KEYS: Mutex<Option<Keys>> = Mutex::new(None);
    let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
    keys.get_or_insert_with(Default::default)
        .entry((name, gx, gy, gz))
        // Profiling only: a handful of distinct keys per run, leaked once each.
        .or_insert_with(|| Box::leak(format!("{name} [{gx}x{gy}x{gz}]").into_boxed_str()))
}

pub(crate) fn gpu_profile() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RAPTOR_GPU_PROFILE").is_ok_and(|v| v != "0"))
}

/// Wall time on the loader thread. DMA overlaps host copies, so only measure
/// waits the loader already performs. Never flush or insert a profiling fence.
#[derive(Clone, Copy, Default)]
pub struct UploadStats {
    pub copy_ms: f64,
    pub wait_ms: f64,
    pub device_bytes: u64,
    pub host_bytes: u64,
}

thread_local! {
    static UPLOAD: std::cell::Cell<Option<UploadStats>> = const { std::cell::Cell::new(None) };
}

/// A thread-bound scope. Restore the outer measurement even on early return.
pub struct UploadScope(Option<UploadStats>, std::marker::PhantomData<*const ()>);

impl UploadScope {
    pub fn begin() -> Self {
        Self(UPLOAD.replace(Some(UploadStats::default())), std::marker::PhantomData)
    }

    pub fn stats(&self) -> UploadStats {
        UPLOAD.get().unwrap_or_default()
    }
}

impl Drop for UploadScope {
    fn drop(&mut self) {
        UPLOAD.set(self.0);
    }
}

#[inline]
pub(crate) fn measure_upload<T>(bytes: usize, host: bool, op: impl FnOnce() -> T) -> T {
    let Some(mut stats) = UPLOAD.get() else {
        return op();
    };
    let start = std::time::Instant::now();
    let result = op();
    let ms = start.elapsed().as_secs_f64() * 1000.;
    if bytes == 0 {
        stats.wait_ms += ms;
    } else {
        stats.copy_ms += ms;
        if host {
            stats.host_bytes += bytes as u64;
        } else {
            stats.device_bytes += bytes as u64;
        }
    }
    UPLOAD.set(Some(stats));
    result
}

#[test]
fn upload_accounting_is_scoped() {
    let outer = UploadScope::begin();
    measure_upload(128, false, || ());
    {
        let inner = UploadScope::begin();
        measure_upload(256, true, || ());
        assert_eq!(inner.stats().host_bytes, 256);
        assert_eq!(inner.stats().device_bytes, 0);
    }
    assert_eq!(outer.stats().device_bytes, 128);
    assert_eq!(outer.stats().host_bytes, 0);
    drop(outer);
    assert!(UPLOAD.get().is_none());
}
