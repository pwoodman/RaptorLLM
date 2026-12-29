//! VRAM admission + idle sleep policy for the 12 GiB RX 6700 XT.
use serde::Serialize;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const DEFAULT_SLEEP_IDLE_SECONDS: u64 = 15 * 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelResidencyState {
    ColdCatalog,
    Loading,
    ActiveGpu,
    CoResident,
    WarmSleep,
}

#[derive(Debug, Clone, Copy)]
pub struct VramBudgetConfig {
    pub vram_total_bytes: u64,
    pub compositor_headroom_bytes: u64,
    pub sleep_idle_seconds: u64,
}

impl Default for VramBudgetConfig {
    fn default() -> Self {
        Self {
            vram_total_bytes: 12_868_124_672,
            compositor_headroom_bytes: 900 * 1024 * 1024,
            sleep_idle_seconds: DEFAULT_SLEEP_IDLE_SECONDS,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResidentModel {
    pub id: String,
    pub vram_bytes: u64,
    pub state: ModelResidencyState,
    pub last_used: Instant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Admission {
    /// Fits next to the current residents.
    Fits,
    /// Fits only after sleeping these models (least recently used first).
    EvictFirst(Vec<String>),
    /// Larger than the whole usable budget.
    TooLarge,
}

#[derive(Debug)]
pub struct VramGovernor {
    pub cfg: VramBudgetConfig,
    models: BTreeMap<String, ResidentModel>,
    requests: BTreeMap<String, Arc<Mutex<Instant>>>,
}

/// A request that can outlive the handler, for example a streamed bridge reply.
pub struct ModelUse(Arc<Mutex<Instant>>);

impl Drop for ModelUse {
    fn drop(&mut self) {
        *self.0.lock().unwrap() = Instant::now();
    }
}

impl VramGovernor {
    pub fn new(cfg: VramBudgetConfig) -> Self {
        Self {
            cfg,
            models: BTreeMap::new(),
            requests: BTreeMap::new(),
        }
    }

    pub fn usable_bytes(&self) -> u64 {
        self.cfg.vram_total_bytes.saturating_sub(self.cfg.compositor_headroom_bytes)
    }

    pub fn resident_bytes(&self) -> u64 {
        self.models
            .values()
            .filter(|m| {
                matches!(
                    m.state,
                    ModelResidencyState::ActiveGpu | ModelResidencyState::CoResident | ModelResidencyState::Loading
                )
            })
            .map(|m| m.vram_bytes)
            .sum()
    }

    pub fn plan(&self, candidate_bytes: u64) -> Admission {
        let usable = self.usable_bytes();
        if candidate_bytes > usable {
            return Admission::TooLarge;
        }
        let mut used = self.resident_bytes();
        if used.saturating_add(candidate_bytes) <= usable {
            return Admission::Fits;
        }
        let mut live: Vec<&ResidentModel> = self
            .models
            .values()
            .filter(|m| matches!(m.state, ModelResidencyState::ActiveGpu | ModelResidencyState::CoResident))
            .collect();
        live.sort_by_key(|m| m.last_used);
        let mut evict = Vec::new();
        for m in live {
            if used.saturating_add(candidate_bytes) <= usable {
                break;
            }
            used -= m.vram_bytes.min(used);
            evict.push(m.id.clone());
        }
        if used.saturating_add(candidate_bytes) > usable {
            return Admission::TooLarge;
        }
        Admission::EvictFirst(evict)
    }

    pub fn set_state(&mut self, id: &str, vram_bytes: u64, state: ModelResidencyState, now: Instant) {
        if matches!(state, ModelResidencyState::ColdCatalog | ModelResidencyState::WarmSleep) {
            self.requests.remove(id);
        }
        let e = self.models.entry(id.to_string()).or_insert(ResidentModel {
            id: id.to_string(),
            vram_bytes,
            state,
            last_used: now,
        });
        e.vram_bytes = vram_bytes;
        e.state = state;
        e.last_used = now;
    }

    pub fn park(&mut self, id: &str) {
        if let Some(model) = self.models.get_mut(id) {
            model.state = ModelResidencyState::CoResident;
        }
    }

    pub fn touch(&mut self, id: &str, now: Instant) {
        if let Some(m) = self.models.get_mut(id) {
            m.last_used = now;
        }
    }

    pub fn track_request(&mut self, id: &str) -> ModelUse {
        let last = self
            .requests
            .entry(id.to_owned())
            .or_insert_with(|| Arc::new(Mutex::new(Instant::now())));
        ModelUse(Arc::clone(last))
    }

    pub fn state_of(&self, id: &str) -> ModelResidencyState {
        self.models.get(id).map(|m| m.state).unwrap_or(ModelResidencyState::ColdCatalog)
    }

    /// Models whose idle time exceeded the sleep threshold (`sleep_idle_seconds == 0` disables idle sleep).
    pub fn idle_candidates(&self, now: Instant) -> Vec<String> {
        self.idle_candidates_with_limit(now, self.cfg.sleep_idle_seconds)
    }

    /// Like [`Self::idle_candidates`], using an explicit `limit_secs` threshold (`0` disables idle sleep).
    pub fn idle_candidates_with_limit(&self, now: Instant, limit_secs: u64) -> Vec<String> {
        if limit_secs == 0 {
            return Vec::new();
        }
        let limit = Duration::from_secs(limit_secs);
        self.models
            .values()
            .filter(|m| matches!(m.state, ModelResidencyState::ActiveGpu | ModelResidencyState::CoResident))
            .filter(|m| now.duration_since(m.last_used) >= limit)
            .filter(|m| {
                // The map holds one reference. Any additional owners are live requests.
                self.requests
                    .get(&m.id)
                    .is_none_or(|last| Arc::strong_count(last) == 1 && now.duration_since(*last.lock().unwrap()) >= limit)
            })
            .map(|m| m.id.clone())
            .collect()
    }

    pub fn snapshot(&self) -> Vec<ResidentModel> {
        self.models.values().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: u64 = 1 << 30;

    #[test]
    fn admission_fits_evicts_and_rejects() {
        let t0 = Instant::now();
        let mut g = VramGovernor::new(VramBudgetConfig::default());
        assert_eq!(g.plan(6 * GIB), Admission::Fits);
        g.set_state("main9b", 6 * GIB, ModelResidencyState::ActiveGpu, t0);
        g.set_state("asr", 2 * GIB, ModelResidencyState::CoResident, t0 + Duration::from_secs(1));
        assert_eq!(g.plan(2 * GIB), Admission::Fits);
        match g.plan(10 * GIB) {
            Admission::EvictFirst(v) => assert_eq!(v, vec!["main9b".to_string(), "asr".to_string()]),
            o => panic!("{o:?}"),
        }
        assert_eq!(g.plan(13 * GIB), Admission::TooLarge);
        // Un-evictable Loading model consuming VRAM must return TooLarge rather than empty EvictFirst.
        let mut g2 = VramGovernor::new(VramBudgetConfig::default());
        g2.set_state("loading", 9 * GIB, ModelResidencyState::Loading, t0);
        assert_eq!(g2.plan(3 * GIB), Admission::TooLarge);
    }

    #[test]
    fn concurrent_requests_keep_model_awake_until_last_reply_ends() {
        let mut g = VramGovernor::new(VramBudgetConfig::default());
        let now = Instant::now();
        g.set_state("chat", GIB, ModelResidencyState::ActiveGpu, now - Duration::from_secs(1000));
        let first = g.track_request("chat");
        let second = g.track_request("chat");
        drop(first);
        assert!(g.idle_candidates(now + Duration::from_secs(1800)).is_empty());
        drop(second);
        assert!(g.idle_candidates(now + Duration::from_secs(899)).is_empty());
        assert_eq!(g.idle_candidates(Instant::now() + Duration::from_secs(900)), ["chat"]);
    }

    #[test]
    fn idle_timeout_runs_from_last_use_and_can_be_disabled() {
        let mut g = VramGovernor::new(VramBudgetConfig::default());
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        g.set_state("chat", GIB, ModelResidencyState::ActiveGpu, start);
        assert!(g.idle_candidates(at(899)).is_empty());
        g.touch("chat", at(899));
        assert!(g.idle_candidates(at(1798)).is_empty());
        assert_eq!(g.idle_candidates(at(1799)), ["chat"]);
        g.cfg.sleep_idle_seconds = 0;
        assert!(g.idle_candidates(at(86400)).is_empty());
    }

    #[test]
    fn idle_sleep_selection() {
        let t0 = Instant::now();
        let mut g = VramGovernor::new(VramBudgetConfig {
            sleep_idle_seconds: 10,
            ..Default::default()
        });
        g.set_state("a", GIB, ModelResidencyState::ActiveGpu, t0);
        assert!(g.idle_candidates(t0 + Duration::from_secs(5)).is_empty());
        assert_eq!(g.idle_candidates(t0 + Duration::from_secs(11)), vec!["a".to_string()]);
        g.set_state("a", GIB, ModelResidencyState::WarmSleep, t0);
        assert!(g.idle_candidates(t0 + Duration::from_secs(99)).is_empty());
    }
}
