//! Immutable startup measurements, retained only for the lifetime of the engine.
use serde::{Deserialize, Serialize};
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
    upload: Option<raptor_vk::UploadScope>,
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
            upload: _vulkan.then(raptor_vk::UploadScope::begin),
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

/// Request-local decode work. The existing mtp_* fields also count other
/// sources, so attribute each successful verify at the call site instead.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct DraftCounters {
    /// Completed verifies at widths one through three, including rejected chains.
    #[serde(default, skip_serializing_if = "no_depths")]
    pub depths: [usize; 3],
    pub steps: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub setup_ms: f64,
    pub verify_ms: f64,
    pub step_ms: f64,
}

fn no_depths(depths: &[usize; 3]) -> bool {
    *depths == [0; 3]
}

impl DraftCounters {
    fn empty(&self) -> bool {
        self.steps == 0
    }

    fn add(&mut self, other: Self) {
        for (total, n) in self.depths.iter_mut().zip(other.depths) {
            *total += n;
        }
        self.steps += other.steps;
        self.proposed += other.proposed;
        self.accepted += other.accepted;
        self.setup_ms += other.setup_ms;
        self.verify_ms += other.verify_ms;
        self.step_ms += other.step_ms;
    }

    pub(super) fn record_verify(&mut self, start: Instant, verify: Instant, proposed: usize) {
        self.setup_ms += (verify - start).as_secs_f64() * 1000.;
        self.verify_ms += verify.elapsed().as_secs_f64() * 1000.;
        self.proposed += proposed;
        if (1..=3).contains(&proposed) {
            self.depths[proposed - 1] += 1;
        }
    }

    pub(super) fn verified(&mut self, start: Instant, verify: Instant, proposed: usize) -> Step<'_> {
        self.record_verify(start, verify, proposed);
        self.step(start)
    }

    pub(super) fn step(&mut self, start: Instant) -> Step<'_> {
        self.steps += 1;
        Step { counters: self, start }
    }
}

/// Close the whole step on every exit, including rollback and early stops.
pub(super) struct Step<'a> {
    counters: &'a mut DraftCounters,
    start: Instant,
}

impl Step<'_> {
    pub(super) fn accept(&mut self) {
        self.counters.accepted += 1;
    }
}

impl Drop for Step<'_> {
    fn drop(&mut self) {
        self.counters.step_ms += self.start.elapsed().as_secs_f64() * 1000.;
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DriveAbstainReason {
    Disabled,
    Unsupported,
    NoVerifyCapacity,
    NativePreferred,
    OtherSourcePreferred,
    CostGate,
    NoMatchingRule,
    RequestConstraints,
}

fn is_zero_f64(value: &f64) -> bool {
    *value == 0.0
}

fn is_zero_usize(value: &usize) -> bool {
    *value == 0
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DraftProfile {
    /// Opt-in benchmark data. Never persist individual steps in desktop history.
    #[serde(skip)]
    pub trace: Option<Box<DecodeTrace>>,
    /// Largest number of decode rows evaluated in one multi-slot forward.
    #[serde(skip_serializing_if = "is_zero_usize")]
    pub max_slot_decode_rows: usize,
    #[serde(skip_serializing_if = "DraftCounters::empty")]
    pub drive: DraftCounters,
    /// Recorded decisions only; absence means the path did not report a reason.
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub drive_abstain_reasons: std::collections::BTreeMap<DriveAbstainReason, u64>,
    #[serde(skip_serializing_if = "crate::raptor::policy::RuleCounters::is_empty")]
    pub drive_positions: crate::raptor::policy::RuleCounters,
    #[serde(skip_serializing_if = "crate::raptor::policy::AttributionCounters::is_empty")]
    pub drive_attribution: crate::raptor::policy::AttributionCounters,
    #[serde(skip_serializing_if = "is_zero_f64")]
    pub drive_scan_ms: f64,
    #[serde(skip_serializing_if = "DraftCounters::empty")]
    pub mtp: DraftCounters,
    #[serde(skip_serializing_if = "DraftCounters::empty")]
    pub lookup: DraftCounters,
    #[serde(skip_serializing_if = "DraftCounters::empty")]
    pub model: DraftCounters,
    #[serde(skip_serializing_if = "DraftCounters::empty")]
    pub dflash: DraftCounters,
    #[serde(skip_serializing_if = "DraftCounters::empty")]
    pub self_draft: DraftCounters,
    #[serde(skip_serializing_if = "DraftCounters::empty")]
    pub plain: DraftCounters,
}

impl DraftProfile {
    pub fn merge(&mut self, other: &Self) {
        self.max_slot_decode_rows = self.max_slot_decode_rows.max(other.max_slot_decode_rows);
        self.drive.add(other.drive);
        self.drive_positions.merge(&other.drive_positions);
        self.drive_attribution.merge(&other.drive_attribution);
        self.drive_scan_ms += other.drive_scan_ms;
        for (&reason, &count) in &other.drive_abstain_reasons {
            *self.drive_abstain_reasons.entry(reason).or_default() += count;
        }
        self.mtp.add(other.mtp);
        self.lookup.add(other.lookup);
        self.model.add(other.model);
        self.dflash.add(other.dflash);
        self.self_draft.add(other.self_draft);
        self.plain.add(other.plain);
    }

    pub fn record_drive_abstain(&mut self, reason: DriveAbstainReason) {
        *self.drive_abstain_reasons.entry(reason).or_default() += 1;
    }
}

#[test]
fn drive_abstention_counts_merge_and_round_trip() {
    let mut first = DraftProfile::default();
    let mut second = DraftProfile::default();
    first.max_slot_decode_rows = 2;
    second.max_slot_decode_rows = 4;
    first.record_drive_abstain(DriveAbstainReason::NativePreferred);
    second.record_drive_abstain(DriveAbstainReason::NativePreferred);
    second.record_drive_abstain(DriveAbstainReason::CostGate);
    first.merge(&second);
    let encoded = serde_json::to_vec(&first).unwrap();
    let decoded: DraftProfile = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded.max_slot_decode_rows, 4);
    assert_eq!(decoded.drive_abstain_reasons[&DriveAbstainReason::NativePreferred], 2);
    assert_eq!(decoded.drive_abstain_reasons[&DriveAbstainReason::CostGate], 1);
    let old: DraftProfile = serde_json::from_str("{}").unwrap();
    assert!(old.drive_abstain_reasons.is_empty());
}

pub fn build_features() -> [bool; 2] {
    [cfg!(feature = "vulkan"), cfg!(feature = "hip")]
}

#[derive(Clone, Debug, Serialize)]
pub struct NativePolicy {
    pub mode: &'static str,
    pub max_depth: usize,
    pub cache_slots: Option<usize>,
    pub head_slots: usize,
}

/// Per-load allocation subsets. These overlap the engine totals. In particular
/// the verifier is shared between sources, even on a request that skips it.
#[derive(Clone, Default, Debug, Serialize)]
pub struct DraftMemory {
    pub native_policy: Option<NativePolicy>,
    pub mtp_loaded: bool,
    pub mtp_device_bytes: Option<u64>,
    pub mtp_host_expert_bytes: Option<u64>,
    pub verify_device_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lookup_verify_rows: Option<usize>,
    pub drive_estimated_bytes: Option<u64>,
    pub model: Option<super::Allocation>,
    pub dflash_device_bytes: Option<u64>,
}

/// Bounded diagnostic stream for a single solo decode. No token IDs or text.
/// A target token produced by a verify is only credited on the next emission.
#[derive(Clone, Debug, Default, Serialize)]
pub struct DecodeTrace {
    pub steps: Vec<Decision>,
    dropped_steps: usize,
    handoffs: usize,
    pub(super) warmup_ms: f64,
    pub(super) before_layers: Vec<(usize, crate::expert_cache::CacheTotals)>,
    pub prefill_layers: Vec<(usize, crate::expert_cache::CacheTotals)>,
    #[serde(skip)]
    pending: Option<(Instant, super::DraftBreakdown)>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Decision {
    context: usize,
    active_slots: usize,
    pub(super) eligible: Vec<&'static str>,
    pub(super) reason: &'static str,
    source: &'static str,
    pub(super) requested: usize,
    /// A recency miss produced a candidate, possibly declined by the cost gate.
    pub(super) recycled: bool,
    proposed: usize,
    verified: usize,
    accepted: usize,
    committed: usize,
    next: Option<&'static str>,
    pub(super) lookup_ms: f64,
    pub(super) position_ms: Vec<f64>,
    verify_ms: f64,
    restore_ms: f64,
    rollback: bool,
    step_ms: f64,
    confidence: Option<Vec<f32>>,
}

impl DecodeTrace {
    const LIMIT: usize = 4096;

    pub fn numbered_lookup_verifications(&self) -> usize {
        self.steps
            .iter()
            .filter(|step| step.source == "lookup" && step.eligible.contains(&"numbered_lookup"))
            .count()
    }

    pub(super) fn begin(&mut self, start: Instant, context: usize, counts: super::DraftBreakdown) -> Option<&mut Decision> {
        if self.steps.len() == Self::LIMIT {
            self.dropped_steps += 1;
            return None;
        }
        self.pending = Some((start, counts));
        self.steps.push(Decision {
            context,
            active_slots: 1,
            eligible: vec!["plain"],
            reason: "ineligible",
            source: "plain",
            ..Default::default()
        });
        self.steps.last_mut()
    }

    pub(super) fn finish(&mut self, counts: super::DraftBreakdown, terminal: bool) {
        let Some((start, before)) = self.pending.take() else { return };
        let d = self.steps.last_mut().unwrap();
        d.step_ms = start.elapsed().as_secs_f64() * 1000.;
        for (name, a, b) in [
            ("native", before.native, counts.native),
            ("drive", before.drive, counts.drive),
            ("lookup", before.lookup, counts.lookup),
            ("other", before.other, counts.other),
        ] {
            if b.proposed == a.proposed {
                continue;
            }
            d.source = name;
            d.reason = "verified";
            d.proposed = b.proposed - a.proposed;
            d.accepted = b.accepted - a.accepted;
            d.committed = b.emitted - a.emitted;
            // EOG, stop and cancellation inside the prefix do not reject the next position.
            d.verified = (d.accepted + usize::from(!terminal)).min(d.proposed);
            d.verify_ms = b.verify_ms - a.verify_ms;
            d.restore_ms = b.restore_ms - a.restore_ms;
            d.rollback = d.committed < d.proposed;
            break;
        }
    }

    pub(super) fn emitted_target(&mut self) {
        if self.dropped_steps != 0 {
            return;
        }
        if let Some(d) = self.steps.last_mut().filter(|d| d.next.is_none()) {
            d.next = Some(if d.proposed == 0 {
                "target"
            } else if d.accepted == d.proposed {
                "bonus"
            } else {
                "correction"
            });
            d.committed += 1;
        }
    }

    pub(super) fn handoff(&mut self) {
        self.handoffs += 1;
    }
}

#[test]
fn trace_censors_tails_and_only_credits_emissions() {
    let mut trace = DecodeTrace::default();
    let mut c = super::DraftBreakdown::default();
    trace.begin(Instant::now(), 100, c);
    c.native.proposed = 3;
    c.native.accepted = 1;
    c.native.emitted = 1;
    trace.finish(c, false);
    assert_eq!(trace.steps[0].verified, 2);
    assert_eq!(trace.steps[0].committed, 1);
    trace.emitted_target();
    assert_eq!(trace.steps[0].next, Some("correction"));
    assert_eq!(trace.steps[0].committed, 2);
    trace.begin(Instant::now(), 102, c);
    c.native.proposed += 3;
    c.native.accepted += 1;
    trace.finish(c, true);
    assert_eq!(trace.steps[1].verified, 1);
    assert_eq!(trace.steps[1].committed, 0);
    assert!(trace.steps[1].rollback);
    for i in 2..=DecodeTrace::LIMIT {
        trace.begin(Instant::now(), i, c);
        trace.finish(c, false);
    }
    assert_eq!(trace.steps.len(), DecodeTrace::LIMIT);
    assert_eq!(trace.dropped_steps, 1);
}
