//! Model lifetime registry. The server holds its load lock while acting on
//! a plan. A plan is a snapshot and never changes the registry by itself.
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const DEFAULT_SLEEP_IDLE_SECONDS: u64 = 900;

#[derive(Clone, Copy, Debug, Serialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum ModelResidencyState {
    ColdCatalog = 0,
    Loading = 1,
    ActiveGpu = 2,
    CoResident = 3,
    WarmSleep = 4,
}

#[derive(Clone, Copy, Debug)]
pub struct VramBudgetConfig {
    pub vram_total_bytes: u64,
    pub compositor_headroom_bytes: u64,
    pub sleep_idle_seconds: u64,
}

impl Default for VramBudgetConfig {
    fn default() -> Self {
        // Preserve the public estimate for callers without device telemetry.
        // The server supplies the selected GPU's budget on every load.
        Self {
            vram_total_bytes: 12 << 30,
            compositor_headroom_bytes: 900 << 20,
            sleep_idle_seconds: DEFAULT_SLEEP_IDLE_SECONDS,
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
pub enum Admission {
    Fits,
    EvictFirst(Vec<String>),
    /// No safe plan, even if all reclaimable models were unloaded.
    TooLarge,
}

#[derive(Debug, Clone)]
pub struct ResidentModel {
    pub id: String,
    pub state: ModelResidencyState,
    pub last_used: Instant,
    pub vram_bytes: u64,
}

// The governor owns one reference per generation of a model. Resetting the
// slot detaches outstanding handles, so an old reply cannot touch a reload.
#[derive(Debug, Default)]
struct Slot {
    model: Option<ResidentModel>,
    completion: Option<Arc<Mutex<Instant>>>,
}

pub struct ModelUse {
    completion: Arc<Mutex<Instant>>,
}

impl Drop for ModelUse {
    fn drop(&mut self) {
        let mut stamp = self.completion.lock().unwrap_or_else(|p| p.into_inner());
        *stamp = Instant::now();
    }
}

#[derive(Debug)]
pub struct VramGovernor {
    pub cfg: VramBudgetConfig,
    slots: BTreeMap<String, Slot>,
}

impl VramGovernor {
    pub fn new(cfg: VramBudgetConfig) -> Self {
        Self {
            cfg,
            slots: BTreeMap::default(),
        }
    }

    pub fn usable_bytes(&self) -> u64 {
        self.cfg.vram_total_bytes.saturating_sub(self.cfg.compositor_headroom_bytes)
    }

    pub fn state_of(&self, id: &str) -> ModelResidencyState {
        self.slots
            .get(id)
            .and_then(|s| s.model.as_ref())
            .map_or(ModelResidencyState::ColdCatalog, |m| m.state)
    }

    pub fn set_state(&mut self, id: &str, vram_bytes: u64, state: ModelResidencyState, now: Instant) {
        let slot = self.slots.entry(id.to_owned()).or_default();
        use ModelResidencyState::*;
        if matches!(state, ColdCatalog | WarmSleep) {
            slot.completion = None;
        }
        slot.model = Some(ResidentModel {
            id: id.into(),
            state,
            last_used: now,
            vram_bytes,
        });
    }

    fn registered(&mut self, id: &str) -> Option<&mut ResidentModel> {
        self.slots.get_mut(id)?.model.as_mut()
    }

    pub fn park(&mut self, id: &str) {
        if let Some(model) = self.registered(id) {
            if model.state == ModelResidencyState::ActiveGpu {
                model.state = ModelResidencyState::CoResident;
            }
        }
    }

    pub fn touch(&mut self, id: &str, now: Instant) {
        if let Some(model) = self.registered(id) {
            model.last_used = model.last_used.max(now);
        }
    }

    pub fn track_request(&mut self, id: &str) -> ModelUse {
        let slot = self.slots.entry(id.into()).or_default();
        let stamp = slot.completion.get_or_insert_with(|| Arc::new(Mutex::new(Instant::now())));
        ModelUse { completion: stamp.clone() }
    }

    pub fn snapshot(&self) -> Vec<ResidentModel> {
        self.slots.values().filter_map(|s| s.model.clone()).collect()
    }

    fn table(&self, now: Option<Instant>) -> Table<'_> {
        // A common reference preserves ordering at sub-second precision, even
        // with a simulated future clock. Idle checks use the supplied clock.
        let origin = now.unwrap_or_else(|| {
            self.slots
                .values()
                .filter_map(|s| s.model.as_ref().map(|model| model.last_used))
                .max()
                .unwrap_or_else(Instant::now)
                .max(Instant::now())
        });
        let mut table = Table::default();
        for slot in self.slots.values() {
            let Some(model) = &slot.model else { continue };
            let mut time = model.last_used;
            let mut leased = false;
            if let Some(done) = &slot.completion {
                leased = Arc::strong_count(done) > 1;
                time = time.max(*done.lock().unwrap_or_else(|p| p.into_inner()));
            }
            let elapsed = origin.saturating_duration_since(time);
            table.rows.push(Residency {
                index: table.names.len() as u64,
                bytes: model.vram_bytes,
                seconds: elapsed.as_secs(),
                nanos: elapsed.subsec_nanos(),
                phase: model.state,
                leased,
            });
            table.names.push(&model.id);
        }
        table
    }

    pub fn resident_bytes(&self) -> u64 {
        let data = self.table(None);
        policy::bytes(&data.rows)
    }

    pub fn plan(&self, candidate_bytes: u64) -> Admission {
        let mut table = self.table(None);
        match policy::admit(&mut table.rows, self.usable_bytes(), candidate_bytes) {
            u64::MAX => Admission::TooLarge,
            0 => Admission::Fits,
            count => Admission::EvictFirst(table.selected(count)),
        }
    }

    pub fn idle_candidates(&self, now: Instant) -> Vec<String> {
        self.idle_candidates_with_limit(now, self.cfg.sleep_idle_seconds)
    }

    pub fn idle_candidates_with_limit(&self, now: Instant, limit_secs: u64) -> Vec<String> {
        let mut table = self.table(Some(now));
        let count = policy::idle(&mut table.rows, limit_secs);
        table.selected(count)
    }
}

#[derive(Default)]
struct Table<'a> {
    rows: Vec<Residency>,
    names: Vec<&'a str>,
}

impl Table<'_> {
    fn selected(&self, count: u64) -> Vec<String> {
        self.rows[..count as usize]
            .iter()
            .map(|row| self.names[row.index as usize].to_owned())
            .collect()
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Residency {
    index: u64,
    bytes: u64,
    seconds: u64,
    nanos: u32,
    phase: ModelResidencyState,
    leased: bool,
}

#[cfg(feature = "blood")]
mod policy {
    use super::Residency;
    unsafe extern "C" {
        fn raptor_resident_bytes(rows: *const Residency, count: usize) -> u64;
        fn raptor_idle_models(rows: *mut Residency, count: usize, timeout: u64) -> u64;
        fn raptor_admit_model(rows: *mut Residency, count: usize, budget: u64, demand: u64) -> u64;
    }
    // Blood borrows only the flat table for this call. It may reorder or
    // compact complete rows, never holding pointers to IDs or host clocks.
    pub fn bytes(rows: &[Residency]) -> u64 {
        raptor_blood::checked(unsafe { raptor_resident_bytes(rows.as_ptr(), rows.len()) })
    }
    pub fn idle(rows: &mut [Residency], timeout: u64) -> u64 {
        raptor_blood::checked(unsafe { raptor_idle_models(rows.as_mut_ptr(), rows.len(), timeout) })
    }
    pub fn admit(rows: &mut [Residency], budget: u64, demand: u64) -> u64 {
        raptor_blood::checked(unsafe { raptor_admit_model(rows.as_mut_ptr(), rows.len(), budget, demand) })
    }
}

// Toolchains without a native Blood runtime (including cross-builds) use
// exact 128-bit accounting. Each allocation is a u64 on a 64-bit host.
#[cfg(not(feature = "blood"))]
mod policy {
    use super::{ModelResidencyState::*, Residency};
    use std::cmp::Reverse;

    fn live(r: &Residency) -> bool {
        matches!(r.phase, ActiveGpu | CoResident) && !r.leased
    }
    fn total(rows: &[Residency]) -> u128 {
        rows.iter()
            .filter(|r| !matches!(r.phase, WarmSleep | ColdCatalog))
            .map(|r| u128::from(r.bytes))
            .sum()
    }
    pub fn bytes(rows: &[Residency]) -> u64 {
        total(rows).try_into().unwrap_or(u64::MAX)
    }
    pub fn idle(rows: &mut [Residency], timeout: u64) -> u64 {
        let mut count = 0;
        for i in 0..rows.len() {
            if timeout != 0 && live(&rows[i]) && rows[i].seconds >= timeout {
                rows.swap(i, count);
                count += 1;
            }
        }
        count as u64
    }
    pub fn admit(rows: &mut [Residency], budget: u64, demand: u64) -> u64 {
        let excess = (total(rows) + u128::from(demand)).saturating_sub(u128::from(budget));
        if excess == 0 {
            return 0;
        }
        let reclaim = |r: &Residency| live(r) && r.bytes > 0;
        rows.sort_unstable_by_key(|r| (!reclaim(r), Reverse((r.seconds, r.nanos)), r.index));
        let mut freed = 0u128;
        for (i, row) in rows.iter().take_while(|r| reclaim(r)).enumerate() {
            freed += u128::from(row.bytes);
            if freed >= excess {
                return i as u64 + 1;
            }
        }
        u64::MAX
    }
}

#[cfg(test)]
mod tests {
    use super::{Admission::*, ModelResidencyState::*, *};
    use std::time::Duration;

    fn registry(limit: u64) -> VramGovernor {
        VramGovernor::new(VramBudgetConfig {
            vram_total_bytes: limit,
            compositor_headroom_bytes: 0,
            sleep_idle_seconds: 10,
        })
    }

    #[test]
    fn pressure_reclaims_a_stable_lru_prefix_and_never_a_load() {
        let mut g = registry(100);
        let when = Instant::now();
        assert_eq!(g.plan(100), Fits);
        g.set_state("a", 40, ActiveGpu, when + Duration::from_millis(1));
        g.set_state("b", 10, ActiveGpu, when);
        g.park("b");
        g.set_state("c", 10, CoResident, when);
        g.set_state("d", 40, Loading, when);
        g.set_state("ignored", 99, WarmSleep, when);
        g.park("ignored");
        assert_eq!(g.resident_bytes(), 100);
        assert_eq!(g.plan(0), Fits);
        assert_eq!(g.plan(10), EvictFirst(vec!["b".into()]));
        assert_eq!(g.plan(20), EvictFirst(vec!["b".into(), "c".into()]));
        assert_eq!(g.plan(60), EvictFirst(vec!["b".into(), "c".into(), "a".into()]));
        assert_eq!(g.plan(61), TooLarge);
        assert_eq!(g.state_of("b"), CoResident);
        assert_eq!(g.state_of("ignored"), WarmSleep);
    }

    #[test]
    fn accounting_does_not_wrap_or_assume_a_device_capacity() {
        let mut g = registry(u64::MAX);
        let t = Instant::now();
        g.set_state("x", u64::MAX, ActiveGpu, t);
        g.set_state("y", 1, ActiveGpu, t);
        assert_eq!(g.resident_bytes(), u64::MAX);
        assert_eq!(g.plan(0), EvictFirst(vec!["x".into()]));
        g.cfg.compositor_headroom_bytes = u64::MAX;
        assert_eq!(g.plan(1), TooLarge);
        assert_eq!(g.plan(0), EvictFirst(vec!["x".into(), "y".into()]));
    }

    #[test]
    fn idle_clock_and_streams_are_scoped_to_one_model_generation() {
        let mut g = registry(10);
        let t = Instant::now();
        g.set_state("m", 10, ActiveGpu, t);
        let first = g.track_request("m");
        let second = g.track_request("m");
        drop(first);
        assert_eq!(g.plan(1), TooLarge);
        let future = t + Duration::from_secs(60);
        assert!(g.idle_candidates(future).is_empty());
        drop(second);
        assert!(g.idle_candidates(Instant::now() + Duration::from_secs(9)).is_empty());
        assert_eq!(g.idle_candidates(Instant::now() + Duration::from_secs(10)), ["m"]);
        let late = g.track_request("m");
        g.set_state("m", 0, WarmSleep, t);
        g.set_state("m", 10, ActiveGpu, future);
        g.touch("m", future + Duration::from_secs(1));
        g.touch("m", t);
        assert!(g.idle_candidates(future + Duration::from_secs(10)).is_empty());
        assert_eq!(g.idle_candidates(future + Duration::from_secs(11)), ["m"]);
        assert!(g.idle_candidates_with_limit(future + Duration::from_secs(11), 0).is_empty());
        drop(late);
    }
}
