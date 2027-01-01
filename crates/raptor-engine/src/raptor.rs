//! Compact, tokenizer-specific coding n-grams. All candidates go through the target verifier.
use raptor_gguf::GgufFile;
use raptor_tok::Tokenizer;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};

mod domains;
#[cfg(feature = "blood")]
mod drive;
pub mod policy;
pub use domains::{Calibration, Trace};

pub const CORPUS: &str = include_str!("raptor/coding.txt");
pub const MAX_BYTES: usize = 4 * 1024 * 1024;
/// Pack file format, independent of the runtime and catalog release numbers.
pub const VERSION: u32 = 1;
pub const DOMAIN_VERSION: u32 = 2;

fn extra_example(examples: &str) -> Result<Option<&str>, String> {
    if examples.len() > 65536 {
        return Err("Additional examples exceed 64 KiB".into());
    }
    Ok((!examples.trim().is_empty()).then_some(examples))
}

/// Only identify published rules when the digest matches. A custom pack can
/// share the same target and format without being the same release.
pub fn pack_version(digest: &str) -> Option<&'static str> {
    #[derive(Deserialize)]
    struct Catalog {
        packs: Vec<Entry>,
    }
    #[derive(Deserialize)]
    struct Entry {
        sha256: String,
        version: String,
    }
    static CATALOG: std::sync::OnceLock<Catalog> = std::sync::OnceLock::new();
    let catalog = CATALOG.get_or_init(|| serde_json::from_str(include_str!("../../../drive/catalog.json")).expect("bundled Drive catalog"));
    catalog.packs.iter().find(|p| p.sha256 == digest).map(|p| p.version.as_str())
}

const ORDER: usize = 8;
const MAX_RULES: usize = 24000;

pub fn available() -> bool {
    cfg!(all(windows, feature = "vulkan")) && !matches!(std::env::var("RAPTOR_DRAFT").as_deref(), Ok("0" | "off"))
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Target {
    pub arch: String,
    pub moe: bool,
    pub vocab: usize,
    pub fingerprint: String,
}
impl Target {
    pub fn identify(g: &GgufFile, t: &Tokenizer) -> Self {
        let arch = g.architecture().unwrap_or_default().to_owned();
        let moe = arch == "qwen4exp" || g.arch_u64("expert_count").unwrap_or(0) > 0;
        let mut hash = Sha256::new();
        hash.update(arch.as_bytes());
        hash.update([u8::from(moe)]);
        for key in ["block_count", "embedding_length", "expert_count", "expert_used_count"] {
            hash.update(g.arch_u64(key).unwrap_or_default().to_le_bytes());
        }
        for id in 0..t.n_vocab() as u32 {
            let b = t.token_bytes_ref(id);
            hash.update((b.len() as u64).to_le_bytes());
            hash.update(b);
            hash.update([u8::from(t.is_eog(id))]);
        }
        // Account for pre-tokenization and merge differences even with the same vocabulary.
        for id in t.encode(CORPUS, false, false) {
            hash.update(id.to_le_bytes());
        }
        Self {
            arch,
            moe,
            vocab: t.n_vocab(),
            fingerprint: format!("{:x}", hash.finalize()),
        }
    }
    fn min_match(&self) -> usize {
        if self.moe {
            5
        } else {
            3
        }
    }
    pub fn family(&self) -> &'static str {
        if self.moe {
            "MoE"
        } else {
            "Dense"
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Pack {
    pub version: u32,
    pub target: Target,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    profiles: Vec<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    caps: Option<[u8; 4]>,
    pub rules: Vec<(Vec<u32>, Vec<u32>)>,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct OfflineReplay {
    pub proposed: u64,
    pub accepted: u64,
    pub attempts: u64,
    pub first_misses: u64,
}

fn replay_tokens(mut context: Vec<u32>, suffix: &[u32], mut propose: impl FnMut(&[u32]) -> Option<Vec<u32>>) -> OfflineReplay {
    let mut result = OfflineReplay::default();
    for (index, &token) in suffix.iter().enumerate() {
        result.attempts += 1;
        if let Some(candidate) = propose(&context) {
            let remaining = &suffix[index..];
            let proposed = candidate.len().min(remaining.len());
            let accepted = candidate.iter().zip(remaining).take(proposed).take_while(|(a, b)| a == b).count();
            result.proposed += proposed as u64;
            result.accepted += accepted as u64;
            if accepted == 0 && proposed != 0 {
                result.first_misses += 1;
            }
        }
        context.push(token);
    }
    result
}

impl Pack {
    /// Replay fixed reference tokens, not model inference or a speed measurement.
    pub fn offline_replay(&self, tok: &Tokenizer, prompt: &str, reference: &str) -> Result<OfflineReplay, String> {
        if prompt.len().saturating_add(reference.len()) > 65536 || reference.is_empty() {
            return Err("Replay requires a reference and at most 64 KiB of text".into());
        }
        if tok.n_vocab() != self.target.vocab {
            return Err("Replay tokenizer vocabulary does not match the pack".into());
        }
        let encoded = serde_json::to_vec(self).map_err(|e| e.to_string())?;
        let pack = Self::decode(&encoded, &self.target)?;
        if pack.template_compatibility(tok) == TemplateCompatibility::Mismatch {
            return Err("Drive pack chat template does not match the model".into());
        }
        let context = tok.encode(prompt, false, false);
        let joined = format!("{prompt}{reference}");
        let full = tok.encode(&joined, false, false);
        if !full.starts_with(&context) {
            return Err("Reference crosses a tokenizer boundary; adjust the prompt".into());
        }
        let suffix = &full[context.len()..];
        if context.len() > 4096 || suffix.is_empty() || suffix.len() > 1024 {
            return Err("Replay requires at most 4096 prompt and 1024 reference tokens".into());
        }
        let drafter = Drafter::new(pack, "offline-replay");
        let route = drafter.route(prompt, tok);
        Ok(replay_tokens(context, suffix, |context| match &route {
            Some(route) => drafter.predict(context, route, 5, tok),
            None => drafter.propose(context, 5, None),
        }))
    }

    /// Return a new pack without the selected pack-local rule ordinals.
    pub fn prune(&self, remove: &[u32]) -> Result<Self, String> {
        let mut selected = vec![false; self.rules.len()];
        for &id in remove {
            let slot = selected.get_mut(id as usize).ok_or("Drive rule index out of range")?;
            if *slot {
                return Err("Duplicate Drive rule index".into());
            }
            *slot = true;
        }
        if selected.iter().all(|&remove| remove) {
            return Err("A Drive pack must retain at least one rule".into());
        }
        let mut result = self.clone();
        result.rules = self
            .rules
            .iter()
            .enumerate()
            .filter(|(index, _)| !selected[*index])
            .map(|(_, rule)| rule.clone())
            .collect();
        if self.version == DOMAIN_VERSION {
            if self.profiles.len() != self.rules.len() {
                return Err("Invalid Drive profile count".into());
            }
            result.profiles = self
                .profiles
                .iter()
                .enumerate()
                .filter(|(index, _)| !selected[*index])
                .map(|(_, profile)| *profile)
                .collect();
        }
        let bytes = serde_json::to_vec(&result).map_err(|error| error.to_string())?;
        Self::decode(&bytes, &result.target)
    }

    pub fn template_hash(tok: &Tokenizer) -> Option<String> {
        tok.chat_template()
            .map(|template| format!("{:x}", Sha256::digest(template.as_bytes())))
    }

    /// Legacy packs have no template identity and cannot establish a match.
    pub fn template_compatibility(&self, tok: &Tokenizer) -> TemplateCompatibility {
        self.template_compatibility_hash(Self::template_hash(tok).as_deref())
    }

    fn template_compatibility_hash(&self, actual: Option<&str>) -> TemplateCompatibility {
        match (self.template_sha256.as_deref(), actual) {
            (Some(expected), Some(actual)) if expected == actual => TemplateCompatibility::Match,
            (Some(_), _) => TemplateCompatibility::Mismatch,
            (None, _) => TemplateCompatibility::Unknown,
        }
    }

    pub fn automatic(target: Target, tok: &Tokenizer) -> Result<Self, String> {
        if let Some(dir) = std::env::var_os("RAPTOR_DRIVE_DIR") {
            use std::io::Read;
            let path = std::path::Path::new(&dir).join(format!("{}.raptor", target.fingerprint));
            if let Ok(file) = std::fs::File::open(path) {
                let mut bytes = Vec::new();
                if file.take(MAX_BYTES as u64 + 1).read_to_end(&mut bytes).is_ok() {
                    if let Ok(pack) = Self::decode(&bytes, &target) {
                        match pack.template_compatibility(tok) {
                            TemplateCompatibility::Match => return Ok(pack),
                            TemplateCompatibility::Unknown => {
                                eprintln!("Raptor Drive: legacy pack does not identify its chat template; compatibility is unknown");
                                return Ok(pack);
                            }
                            TemplateCompatibility::Mismatch => {}
                        }
                    }
                }
                eprintln!("Ignoring incompatible Raptor Drive training output");
            }
        }
        Self::train(target, tok, "")
    }
    pub fn train(target: Target, tok: &Tokenizer, examples: &str) -> Result<Self, String> {
        let example = extra_example(examples)?;
        let mut sequences = Vec::new();
        for line in CORPUS.lines() {
            let (_, code) = line.split_once('|').expect("coding corpus");
            let code = code.replace(r"\\n", "\0").replace(r"\n", "\n").replace('\0', r"\n");
            for name in ["items", "records", "values", "orders"] {
                sequences.push(tok.encode(&code.replace("NAME", name), false, false));
            }
        }
        if let Some(example) = example {
            sequences.push(tok.encode(example, false, false));
        }
        let mut pack = Self::fit(target, &sequences)?;
        pack.template_sha256 = Self::template_hash(tok);
        Ok(pack)
    }

    fn fit(target: Target, sequences: &[Vec<u32>]) -> Result<Self, String> {
        let mut counts = BTreeMap::<&[u32], BTreeMap<u32, u32>>::new();
        let min = target.min_match();
        for seq in sequences {
            for end in min..seq.len() {
                for n in min..=ORDER.min(end) {
                    *counts.entry(&seq[end - n..end]).or_default().entry(seq[end]).or_default() += 1;
                }
            }
        }
        // Keep only confident continuations. Longer one-off contexts can specialize a local pack.
        let mut top = HashMap::new();
        for (context, next) in counts {
            let total: u32 = next.values().sum();
            let (&id, &count) = next.iter().max_by_key(|(_, c)| **c).unwrap();
            if count * 100 >= total * if target.moe { 95 } else { 80 } && (count >= 2 || context.len() >= 6) {
                top.insert(context, (id, count));
            }
        }
        let mut contexts: Vec<_> = top.keys().copied().collect();
        contexts.sort_unstable_by_key(|&ctx| (std::cmp::Reverse(top[ctx].1), std::cmp::Reverse(ctx.len()), ctx));
        let mut rules = Vec::new();
        for ctx in contexts {
            let mut ids = ctx.to_vec();
            for _ in 0..5 {
                let next = (min..=ids.len().min(ORDER)).rev().find_map(|n| top.get(&ids[ids.len() - n..]));
                let Some(&(id, _)) = next else { break };
                ids.push(id);
            }
            let suffix = ids.split_off(ctx.len());
            if suffix.len() >= if target.moe { 3 } else { 2 } {
                rules.push((ids, suffix));
            }
            if rules.len() == MAX_RULES {
                break;
            }
        }
        if rules.is_empty() {
            return Err("No usable coding transitions for this tokenizer".into());
        }
        Ok(Self {
            version: VERSION,
            template_sha256: None,
            profiles: Vec::new(),
            caps: None,
            target,
            rules,
        })
    }

    pub fn decode(data: &[u8], target: &Target) -> Result<Self, String> {
        if data.len() > MAX_BYTES {
            return Err("Drafter too large".into());
        }
        let pack: Self = serde_json::from_slice(data).map_err(|_| "Invalid drafter file")?;
        let valid_format = match (pack.version, pack.caps) {
            (VERSION, None) => pack.profiles.is_empty(),
            (DOMAIN_VERSION, Some(caps)) => {
                pack.profiles.len() == pack.rules.len()
                    && caps.iter().all(|x| (1..=5).contains(x))
                    && pack.profiles.iter().all(|&x| domains::valid_profile(x))
            }
            _ => false,
        };
        if !valid_format
            || pack
                .template_sha256
                .as_ref()
                .is_some_and(|hash| hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
            || pack.target != *target
            || pack.rules.is_empty()
            || pack.rules.len() > MAX_RULES
            || pack.rules.iter().any(|(k, v)| {
                !(if pack.version == VERSION {
                    target.min_match()..=ORDER
                } else {
                    2..=16
                })
                .contains(&k.len())
                    || !(1..=5).contains(&v.len())
                    || k.iter().chain(v).any(|&id| id as usize >= target.vocab)
            })
        {
            return Err("Incompatible drafter version, tokenizer or token IDs".into());
        }
        Ok(pack)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TemplateCompatibility {
    Match,
    Mismatch,
    Unknown,
}

#[derive(Clone, Debug, Serialize)]
pub struct Stats {
    pub version: &'static str,
    pub pack_version: Option<String>,
    pub family: &'static str,
    pub source: &'static str,
    pub rules: usize,
    pub proposed: u64,
    pub accepted: u64,
}

impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Raptor Drive v{}", self.version)?;
        if let Some(version) = self.pack_version.as_deref() {
            write!(f, " · pack v{version}")?;
        }
        write!(f, " · {} {} coding drafter, {} rules", self.source, self.family, self.rules)
    }
}

pub(crate) struct Drafter {
    pub target: Target,
    pub stats: Stats,
    pub digest: Option<String>,
    pub pack_key: String,
    pub prior_store: Option<policy::PriorStore>,
    #[cfg(feature = "blood")]
    index: drive::Table,
    #[cfg(not(feature = "blood"))]
    rule_ids: HashMap<u8, HashMap<Vec<u32>, u32>>,
    #[cfg(not(feature = "blood"))]
    rules: HashMap<Vec<u32>, Vec<u32>>,
    #[cfg(not(feature = "blood"))]
    domains: domains::Tables,
    caps: Option<[u8; 4]>,
    pub estimated_bytes: u64,
}

impl Drafter {
    pub fn new(pack: Pack, source: &'static str) -> Self {
        let count = pack.rules.len();
        let hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&pack).expect("serializable pack")));
        let pack_version = pack_version(&hash).map(str::to_owned);
        let digest = std::env::var("RAPTOR_MEASURE").is_ok_and(|v| v == "1").then_some(hash.clone());
        #[cfg(feature = "blood")]
        let index = drive::Table::new(&pack.rules, &pack.profiles, true);
        #[cfg(feature = "blood")]
        let estimated_bytes = index.bytes();
        #[cfg(not(feature = "blood"))]
        let (rules, rule_ids, domains, estimated_bytes) = {
            let mut domains = domains::Tables::default();
            let mut rule_ids = HashMap::<u8, HashMap<Vec<u32>, u32>>::new();
            for (index, (key, _)) in pack.rules.iter().enumerate() {
                let profile = pack.profiles.get(index).copied().unwrap_or(0);
                rule_ids.entry(profile).or_default().insert(key.clone(), index as u32);
            }
            let rules = if pack.caps.is_some() {
                for (profile, (key, value)) in pack.profiles.into_iter().zip(pack.rules) {
                    domains.entry(profile).or_default().insert(key, value);
                }
                HashMap::new()
            } else {
                pack.rules.into_iter().collect()
            };
            let estimated_bytes = std::iter::once(&rules)
                .chain(domains.values())
                .map(|map| {
                    map.capacity() * std::mem::size_of::<(Vec<u32>, Vec<u32>)>()
                        + map.iter().map(|(k, v)| (k.capacity() + v.capacity()) * 4).sum::<usize>()
                })
                .sum::<usize>()
                + rule_ids
                    .values()
                    .map(|map| {
                        map.capacity() * std::mem::size_of::<(Vec<u32>, u32)>() + map.keys().map(|key| key.capacity() * 4).sum::<usize>()
                    })
                    .sum::<usize>();
            (rules, rule_ids, domains, estimated_bytes)
        };
        let stats = Stats {
            version: crate::release_version(),
            pack_version,
            family: pack.target.family(),
            source,
            rules: count,
            proposed: 0,
            accepted: 0,
        };
        Self {
            target: pack.target,
            digest,
            pack_key: hash,
            prior_store: None,
            stats,
            caps: pack.caps,
            #[cfg(feature = "blood")]
            index,
            #[cfg(not(feature = "blood"))]
            rule_ids,
            #[cfg(not(feature = "blood"))]
            domains,
            #[cfg(not(feature = "blood"))]
            rules,
            estimated_bytes: estimated_bytes as u64,
        }
    }

    // Reserve native MTP's first few proposals for calibration. Only compete
    // when it is missing frequently. Exclude all lookup/pack tokens from this ratio.
    pub fn propose(&self, tokens: &[u32], cap: usize, native: Option<(usize, usize)>) -> Option<Vec<u32>> {
        self.propose_attributed(tokens, cap, native).map(|proposal| proposal.tokens)
    }

    #[cfg(feature = "blood")]
    pub fn propose_attributed(&self, tokens: &[u32], cap: usize, native: Option<(usize, usize)>) -> Option<policy::Proposal> {
        if self.caps.is_some() {
            return None;
        }
        self.index.legacy(tokens, cap, self.target.min_match(), native)
    }

    #[cfg(not(feature = "blood"))]
    pub fn propose_attributed(&self, tokens: &[u32], cap: usize, native: Option<(usize, usize)>) -> Option<policy::Proposal> {
        if cap < 2 || tokens.len() < self.target.min_match() {
            return None;
        }
        if native.is_some_and(|(hits, trials)| trials < 4 || hits * 4 >= trials * 3) {
            return None;
        }
        let (key, prediction) = (self.target.min_match()..=ORDER.min(tokens.len())).rev().find_map(|n| {
            let key = &tokens[tokens.len() - n..];
            self.rules.get(key).map(|value| (key, value))
        })?;
        // The baseline already handles repeats. Only search on an actual rule hit.
        // A repeated suffix alone must never be reported as a pack prediction.
        if crate::lookup::lookup_draft(tokens, 1).1 != 0 {
            return None;
        }
        let take = cap.min(prediction.len());
        (take >= 2).then(|| policy::Proposal {
            tokens: prediction[..take].to_vec(),
            attribution: policy::Attribution {
                route_profile: 0,
                matched_profile: 0,
                rule_id: self.rule_ids.get(&0).and_then(|ids| ids.get(key)).copied(),
                kind: policy::RouteKind::Rule,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn target(moe: bool) -> Target {
        Target {
            arch: "test".into(),
            moe,
            vocab: 100,
            fingerprint: "fixture".into(),
        }
    }
    #[test]
    fn extra_example_preserves_whole_input_and_enforces_byte_limit() {
        let source = "fn main() {\n    let x = 1;\n}\n";
        assert_eq!(extra_example(source).unwrap(), Some(source));
        assert_eq!(extra_example(" \n\t").unwrap(), None);
        assert!(extra_example(&"x".repeat(65536)).is_ok());
        assert!(extra_example(&"x".repeat(65537)).is_err());
    }
    #[test]
    fn offline_replay_advances_only_reference_tokens() {
        let mut contexts = Vec::new();
        let result = replay_tokens(vec![1], &[2, 3, 4], |context| {
            contexts.push(context.to_vec());
            match context.len() {
                1 => Some(vec![2, 9, 9]),
                2 => None,
                _ => Some(vec![8, 8]),
            }
        });
        assert_eq!(contexts, [vec![1], vec![1, 2], vec![1, 2, 3]]);
        assert_eq!(
            (result.attempts, result.proposed, result.accepted, result.first_misses),
            (3, 4, 1, 1)
        );
    }
    #[test]
    fn legacy_and_template_mismatch_are_distinct() {
        let t = target(false);
        let seq: Vec<u32> = (0..20).collect();
        let mut pack = Pack::fit(t.clone(), &[seq.clone(), seq]).unwrap();
        assert_eq!(
            pack.template_compatibility_hash(Some(&"a".repeat(64))),
            TemplateCompatibility::Unknown
        );
        pack.template_sha256 = Some("a".repeat(64));
        assert_eq!(
            pack.template_compatibility_hash(Some(&"a".repeat(64))),
            TemplateCompatibility::Match
        );
        assert_eq!(
            pack.template_compatibility_hash(Some(&"b".repeat(64))),
            TemplateCompatibility::Mismatch
        );
        assert_eq!(pack.template_compatibility_hash(None), TemplateCompatibility::Mismatch);
        pack.template_sha256 = Some("bad".into());
        assert!(Pack::decode(&serde_json::to_vec(&pack).unwrap(), &t).is_err());
    }
    #[test]
    fn coding_profiles_and_compatibility() {
        assert_eq!(CORPUS.lines().count(), 60);
        for moe in [false, true] {
            let t = target(moe);
            let seq: Vec<u32> = (0..20).collect();
            let pack = Pack::fit(t.clone(), &[seq.clone(), seq.clone()]).unwrap();
            let bytes = serde_json::to_vec(&pack).unwrap();
            assert!(Pack::decode(&bytes, &target(!moe)).is_err());
            let mut wrong = t.clone();
            wrong.fingerprint.push('x');
            assert!(Pack::decode(&bytes, &wrong).is_err());
            let mut bad = Pack::decode(&bytes, &t).unwrap();
            bad.rules[0].1[0] = 100;
            assert!(Pack::decode(&serde_json::to_vec(&bad).unwrap(), &t).is_err());
            let d = Drafter::new(pack, "test");
            assert_eq!(d.stats.pack_version, None);
            assert!(d
                .stats
                .to_string()
                .starts_with(&format!("Raptor Drive v{} · test", crate::release_version())));
            assert_eq!(d.propose(&seq[..8], 3, None), Some(vec![8, 9, 10]));
            let attributed = d.propose_attributed(&seq[..8], 3, None).unwrap();
            assert_eq!(attributed.tokens, vec![8, 9, 10]);
            assert_eq!(attributed.attribution.kind, policy::RouteKind::Rule);
            assert!(attributed.attribution.rule_id.is_some());
            assert_eq!(d.propose(&seq[..8], 3, Some((0, 3))), None);
            assert_eq!(d.propose(&seq[..8], 3, Some((3, 4))), None);
            assert_eq!(d.propose(&seq[..8], 3, Some((2, 4))), Some(vec![8, 9, 10]));
            assert_eq!(d.propose(&seq[..8], 1, None), None);
            assert_eq!(d.propose(&[1, 2], 5, None), None);
            let mut input = seq.clone();
            input.extend_from_slice(&seq[..10]);
            assert_eq!(d.propose(&input, 5, None), None);
            assert_eq!(d.propose(&input, 5, Some((0, 8))), None);
            let unseen: Vec<u32> = input.iter().map(|id| id + 40).collect();
            assert_eq!(d.propose(&unseen, 5, None), None);
        }
    }
}
