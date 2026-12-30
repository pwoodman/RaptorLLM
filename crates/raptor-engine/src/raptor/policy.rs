//! Request-local drafting decisions and portable acceptance observations.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Native,
    Drive,
    Dflash,
    DraftModel,
    Lookup,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteKind {
    Rule,
    Binding,
    Local,
}

/// Identifiers describe pack entries and routing categories, never prompt text.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Attribution {
    pub route_profile: u8,
    pub matched_profile: u8,
    pub rule_id: Option<u32>,
    pub kind: RouteKind,
}

pub struct Proposal {
    pub tokens: Vec<u32>,
    pub attribution: Attribution,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AttributionCounters {
    pub entries: Vec<(Attribution, RuleCounters)>,
    pub overflow: RuleCounters,
}

impl AttributionCounters {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.overflow.is_empty()
    }

    pub fn observe(&mut self, attribution: Attribution, proposed: usize, accepted: usize) -> Result<(), &'static str> {
        if let Some((_, counts)) = self.entries.iter_mut().find(|(key, _)| *key == attribution) {
            return counts.observe(proposed, accepted);
        }
        if self.entries.len() >= 256 {
            return self.overflow.observe(proposed, accepted);
        }
        let mut counts = RuleCounters::default();
        counts.observe(proposed, accepted)?;
        self.entries.push((attribution, counts));
        Ok(())
    }

    pub fn merge(&mut self, other: &Self) {
        for (attribution, counts) in &other.entries {
            if let Some((_, existing)) = self.entries.iter_mut().find(|(key, _)| key == attribution) {
                existing.merge(counts);
            } else if self.entries.len() < 256 {
                self.entries.push((*attribution, counts.clone()));
            } else {
                self.overflow.merge(counts);
            }
        }
        self.overflow.merge(&other.overflow);
    }
}

/// Candidates are supplied in the caller's preference order, after checking
/// verifier capacity, request constraints and source-specific gates.
pub fn select(candidates: &[(Source, bool)]) -> Option<Source> {
    candidates.iter().find_map(|&(source, eligible)| eligible.then_some(source))
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RuleCounters {
    pub proposed: [u64; 5],
    pub accepted: [u64; 5],
}

impl RuleCounters {
    pub fn is_empty(&self) -> bool {
        self.proposed == [0; 5]
    }

    pub fn merge(&mut self, other: &Self) {
        for i in 0..5 {
            self.proposed[i] += other.proposed[i];
            self.accepted[i] += other.accepted[i];
        }
    }

    /// Count only verified proposals. Accepted tokens must form a prefix.
    pub fn observe(&mut self, proposed: usize, accepted: usize) -> Result<(), &'static str> {
        if !(1..=5).contains(&proposed) || accepted > proposed {
            return Err("invalid verified draft");
        }
        for i in 0..proposed {
            self.proposed[i] += 1;
            if i < accepted {
                self.accepted[i] += 1;
            }
        }
        Ok(())
    }
}

/// Key by stable target fingerprint and exact pack digest, never a model path.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AcceptancePriors {
    entries: BTreeMap<String, Prior>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Prior {
    pub ema: f64,
    pub observations: u64,
}

impl AcceptancePriors {
    fn key(target: &str, pack: &str) -> Option<String> {
        let valid = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        (valid(target) && valid(pack)).then(|| format!("{target}:{pack}"))
    }

    pub fn get(&self, target: &str, pack: &str) -> Option<Prior> {
        let value = *self.entries.get(&Self::key(target, pack)?)?;
        (value.ema.is_finite() && (0.0..=1.0).contains(&value.ema) && value.observations > 0).then_some(value)
    }

    pub fn observe(&mut self, target: &str, pack: &str, proposed: usize, accepted: usize) -> Result<(), &'static str> {
        let key = Self::key(target, pack).ok_or("invalid target or pack digest")?;
        if proposed == 0 || accepted > proposed {
            return Err("invalid verified draft");
        }
        let rate = accepted as f64 / proposed as f64;
        let old = self.get(target, pack);
        let next = match old {
            Some(prior) => Prior {
                ema: prior.ema * 0.8 + rate * 0.2,
                observations: prior.observations.saturating_add(1),
            },
            None => Prior {
                ema: rate,
                observations: 1,
            },
        };
        self.entries.insert(key, next);
        Ok(())
    }

    pub fn reset(&mut self, target: &str, pack: &str) -> bool {
        Self::key(target, pack).and_then(|key| self.entries.remove(&key)).is_some()
    }
}

#[derive(Serialize, Deserialize)]
struct Event {
    target: String,
    pack: String,
    epoch: u64,
    proposed: u64,
    accepted: u64,
    reset: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    snapshot: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prior: Option<Prior>,
}

fn is_false(value: &bool) -> bool {
    !value
}

/// A lock-protected local journal with atomic snapshots.
#[derive(Clone)]
pub struct PriorStore {
    directory: PathBuf,
}

pub struct PriorTicket {
    target: String,
    pack: String,
    epoch: u64,
    proposed: u64,
    accepted: u64,
}

impl PriorTicket {
    pub fn verified(&mut self, proposed: usize, accepted: usize) -> Result<(), &'static str> {
        if !(1..=5).contains(&proposed) || accepted > proposed {
            return Err("invalid verified draft");
        }
        self.proposed = self.proposed.saturating_add(proposed as u64);
        self.accepted = self.accepted.saturating_add(accepted as u64);
        Ok(())
    }
}

impl PriorStore {
    pub fn new(directory: impl AsRef<Path>) -> Self {
        Self {
            directory: directory.as_ref().to_owned(),
        }
    }

    fn locked<T>(&self, f: impl FnOnce(&Path, &mut AcceptancePriors, &mut BTreeMap<String, u64>) -> io::Result<T>) -> io::Result<T> {
        std::fs::create_dir_all(&self.directory)?;
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(self.directory.join("drive-priors.lock"))?;
        lock.lock()?;
        let path = self.directory.join("drive-priors.jsonl");
        let mut priors = AcceptancePriors::default();
        let mut epochs = BTreeMap::<String, u64>::new();
        let mut snapshot_keys = std::collections::BTreeSet::new();
        let mut events_started = false;
        match std::fs::File::open(&path) {
            Ok(file) => {
                if file.metadata()?.len() > 4 * 1024 * 1024 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "Drive prior journal exceeds 4 MiB"));
                }
                let mut reader = BufReader::new(file);
                loop {
                    let mut line = Vec::new();
                    if reader.read_until(b'\n', &mut line)? == 0 {
                        break;
                    }
                    if line.last() != Some(&b'\n') {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "incomplete Drive prior journal"));
                    }
                    let event: Event = serde_json::from_slice(&line).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    let key = AcceptancePriors::key(&event.target, &event.pack)
                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid Drive prior identity"))?;
                    let epoch = epochs.entry(key.clone()).or_default();
                    if event.snapshot {
                        if events_started || event.reset || event.proposed != 0 || event.accepted != 0 || !snapshot_keys.insert(key.clone())
                        {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid Drive prior snapshot"));
                        }
                        if let Some(prior) = event.prior {
                            if !prior.ema.is_finite() || !(0.0..=1.0).contains(&prior.ema) || prior.observations == 0 {
                                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid Drive prior snapshot"));
                            }
                            priors.entries.insert(key, prior);
                        }
                        *epoch = event.epoch;
                    } else if event.reset {
                        events_started = true;
                        if event.prior.is_some() || event.proposed != 0 || event.accepted != 0 {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid Drive prior reset"));
                        }
                        if event.epoch != epoch.saturating_add(1) {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid Drive prior reset epoch"));
                        }
                        *epoch = event.epoch;
                        priors.reset(&event.target, &event.pack);
                    } else if event.epoch == *epoch {
                        events_started = true;
                        if event.prior.is_some() {
                            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid Drive prior event"));
                        }
                        let proposed = usize::try_from(event.proposed).map_err(|_| io::ErrorKind::InvalidData)?;
                        let accepted = usize::try_from(event.accepted).map_err(|_| io::ErrorKind::InvalidData)?;
                        priors
                            .observe(&event.target, &event.pack, proposed, accepted)
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    } else {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid Drive prior epoch"));
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        f(&path, &mut priors, &mut epochs)
    }

    fn append(path: &Path, event: &Event, priors: &AcceptancePriors, epochs: &BTreeMap<String, u64>) -> io::Result<()> {
        let mut bytes = serde_json::to_vec(event).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        bytes.push(b'\n');
        Self::compact(path, priors, epochs, &bytes)
    }

    fn compact(path: &Path, priors: &AcceptancePriors, epochs: &BTreeMap<String, u64>, next: &[u8]) -> io::Result<()> {
        let keys: std::collections::BTreeSet<_> = priors.entries.keys().chain(epochs.keys()).collect();
        let mut output = Vec::new();
        for key in keys {
            let (target, pack) = key
                .split_once(':')
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid Drive prior identity"))?;
            let event = Event {
                target: target.into(),
                pack: pack.into(),
                epoch: epochs.get(key).copied().unwrap_or(0),
                proposed: 0,
                accepted: 0,
                reset: false,
                snapshot: true,
                prior: priors.entries.get(key).copied(),
            };
            serde_json::to_writer(&mut output, &event).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            output.push(b'\n');
            if output.len().saturating_add(next.len()) > 4 * 1024 * 1024 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "Drive prior snapshot exceeds 4 MiB"));
            }
        }
        output.extend_from_slice(next);
        if output.len() > 4 * 1024 * 1024 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Drive prior snapshot exceeds 4 MiB"));
        }
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let mut tmp = None;
        for _ in 0..32 {
            let name = format!(
                "drive-priors-{}-{}.tmp",
                std::process::id(),
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            );
            let candidate = path.with_file_name(name);
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&candidate) {
                Ok(file) => {
                    tmp = Some((candidate, file));
                    break;
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
        let (tmp, mut file) = tmp.ok_or_else(|| io::Error::new(io::ErrorKind::AlreadyExists, "Cannot create Drive prior snapshot"))?;
        let result = file.write_all(&output).and_then(|_| file.sync_all());
        drop(file);
        let result = result.and_then(|_| std::fs::rename(&tmp, path));
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    pub fn start(&self, target: &str, pack: &str) -> io::Result<(PriorTicket, Option<Prior>)> {
        let key = AcceptancePriors::key(target, pack)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid Drive prior identity"))?;
        self.locked(|_, priors, epochs| {
            Ok((
                PriorTicket {
                    target: target.into(),
                    pack: pack.into(),
                    epoch: *epochs.get(&key).unwrap_or(&0),
                    proposed: 0,
                    accepted: 0,
                },
                priors.get(target, pack),
            ))
        })
    }

    /// Returns false if reset occurred after start or there was no verified draft.
    pub fn complete(&self, ticket: PriorTicket) -> io::Result<bool> {
        let key = AcceptancePriors::key(&ticket.target, &ticket.pack)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid Drive prior identity"))?;
        self.locked(|path, priors, epochs| {
            if ticket.proposed == 0 || *epochs.get(&key).unwrap_or(&0) != ticket.epoch {
                return Ok(false);
            }
            Self::append(
                path,
                &Event {
                    target: ticket.target,
                    pack: ticket.pack,
                    epoch: ticket.epoch,
                    proposed: ticket.proposed,
                    accepted: ticket.accepted,
                    reset: false,
                    snapshot: false,
                    prior: None,
                },
                priors,
                epochs,
            )?;
            Ok(true)
        })
    }

    pub fn reset(&self, target: &str, pack: &str) -> io::Result<()> {
        let key = AcceptancePriors::key(target, pack)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid Drive prior identity"))?;
        self.locked(|path, priors, epochs| {
            let epoch = epochs
                .get(&key)
                .copied()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Drive prior reset epoch overflow"))?;
            Self::append(
                path,
                &Event {
                    target: target.into(),
                    pack: pack.into(),
                    epoch,
                    proposed: 0,
                    accepted: 0,
                    reset: true,
                    snapshot: false,
                    prior: None,
                },
                priors,
                epochs,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_uses_only_eligible_sources_in_supplied_order() {
        assert_eq!(
            select(&[(Source::Native, false), (Source::Drive, true), (Source::Lookup, true)]),
            Some(Source::Drive)
        );
        assert_eq!(select(&[(Source::Drive, false)]), None);
    }

    #[test]
    fn verified_prefix_and_priors_round_trip() {
        let mut counters = RuleCounters::default();
        counters.observe(5, 2).unwrap();
        assert_eq!(counters.proposed, [1; 5]);
        assert_eq!(counters.accepted, [1, 1, 0, 0, 0]);
        assert!(counters.observe(2, 3).is_err());
        let (target, pack) = ("a".repeat(64), "b".repeat(64));
        let mut priors = AcceptancePriors::default();
        priors.observe(&target, &pack, 2, 1).unwrap();
        let bytes = serde_json::to_vec(&priors).unwrap();
        let mut loaded: AcceptancePriors = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(loaded.get(&target, &pack).unwrap().ema, 0.5);
        assert!(loaded.get(&target, &"c".repeat(64)).is_none());
        assert!(loaded.reset(&target, &pack));
        assert!(loaded.get(&target, &pack).is_none());
    }

    #[test]
    fn attribution_is_bounded_and_merges_verified_counts() {
        let mut counters = AttributionCounters::default();
        for id in 0..257 {
            counters
                .observe(
                    Attribution {
                        route_profile: 14,
                        matched_profile: 1,
                        rule_id: Some(id),
                        kind: RouteKind::Rule,
                    },
                    3,
                    2,
                )
                .unwrap();
        }
        assert_eq!(counters.entries.len(), 256);
        assert_eq!(counters.overflow.proposed, [1, 1, 1, 0, 0]);
        let mut merged = AttributionCounters::default();
        merged.merge(&counters);
        merged.merge(&counters);
        assert_eq!(merged.entries[0].1.accepted, [2, 2, 0, 0, 0]);
        assert_eq!(merged.overflow.proposed, [2, 2, 2, 0, 0]);
    }

    #[test]
    fn journal_persists_and_reset_rejects_inflight_ticket() {
        let dir = std::env::temp_dir().join(format!(
            "raptor-prior-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = PriorStore::new(&dir);
        let target = "a".repeat(64);
        let pack = "b".repeat(64);
        let (mut old, prior) = store.start(&target, &pack).unwrap();
        assert!(prior.is_none());
        old.verified(4, 3).unwrap();
        store.reset(&target, &pack).unwrap();
        assert!(!store.complete(old).unwrap());
        let (mut fresh, prior) = store.start(&target, &pack).unwrap();
        assert!(prior.is_none());
        fresh.verified(4, 2).unwrap();
        assert!(store.complete(fresh).unwrap());
        let (_, prior) = PriorStore::new(&dir).start(&target, &pack).unwrap();
        assert_eq!(prior.unwrap().ema, 0.5);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn corrupt_journal_is_not_overwritten() {
        let dir = std::env::temp_dir().join(format!(
            "raptor-prior-corrupt-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("drive-priors.jsonl");
        std::fs::write(&path, b"{\"incomplete\":").unwrap();
        let store = PriorStore::new(&dir);
        assert!(store.reset(&"a".repeat(64), &"b".repeat(64)).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"{\"incomplete\":");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn oversized_snapshot_preserves_original() {
        let dir = std::env::temp_dir().join(format!(
            "raptor-prior-limit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("drive-priors.jsonl");
        std::fs::write(&path, b"existing\n").unwrap();
        let too_large = vec![b'x'; 4 * 1024 * 1024 + 1];
        assert!(PriorStore::compact(&path, &AcceptancePriors::default(), &BTreeMap::new(), &too_large).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"existing\n");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn full_journal_compacts_without_losing_priors_or_reset_epochs() {
        let dir = std::env::temp_dir().join(format!(
            "raptor-prior-compact-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("drive-priors.jsonl");
        let (target, first, second) = ("a".repeat(64), "b".repeat(64), "c".repeat(64));
        let line = serde_json::to_string(&Event {
            target: target.clone(),
            pack: first.clone(),
            epoch: 0,
            proposed: 2,
            accepted: 1,
            reset: false,
            snapshot: false,
            prior: None,
        })
        .unwrap()
            + "\n";
        let count = (4 * 1024 * 1024 - 1) / line.len();
        let mut content = line.repeat(count);
        content.pop();
        content.push_str(&" ".repeat(4 * 1024 * 1024 - 2 - content.len()));
        content.push('\n');
        std::fs::write(&path, content).unwrap();
        let store = PriorStore::new(&dir);
        let (mut stale, _) = store.start(&target, &second).unwrap();
        stale.verified(1, 1).unwrap();
        store.reset(&target, &second).unwrap();
        assert!(!store.complete(stale).unwrap());
        let (_, restored) = PriorStore::new(&dir).start(&target, &first).unwrap();
        let restored = restored.unwrap();
        assert_eq!(restored.ema, 0.5);
        assert_eq!(restored.observations, count as u64);
        assert!(std::fs::metadata(&path).unwrap().len() < 4096);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
