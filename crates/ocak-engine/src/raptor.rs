//! Compact, tokenizer-specific coding n-grams. All candidates go through the target verifier.
use ocak_gguf::GgufFile;
use ocak_tok::Tokenizer;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};

mod domains;
pub use domains::{Calibration, Trace};

pub const CORPUS: &str = include_str!("raptor/coding.txt");
pub const MAX_BYTES: usize = 4 * 1024 * 1024;
/// Pack file format, independent of the runtime and catalog release numbers.
pub const VERSION: u32 = 1;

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
    cfg!(all(windows, feature = "vulkan"))
        && !matches!(std::env::var("RAPTOR_DRAFT").as_deref(), Ok("0" | "off"))
        && !matches!(std::env::var("OCAK_PROMPT_LOOKUP").as_deref(), Ok("0"))
        && std::env::var_os("OCAK_DISABLE_MTP").is_none()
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    profiles: Vec<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    caps: Option<[u8; 4]>,
    pub rules: Vec<(Vec<u32>, Vec<u32>)>,
}

impl Pack {
    pub fn automatic(target: Target, tok: &Tokenizer) -> Result<Self, String> {
        if let Some(dir) = std::env::var_os("RAPTOR_DRIVE_DIR") {
            use std::io::Read;
            let path = std::path::Path::new(&dir).join(format!("{}.raptor", target.fingerprint));
            if let Ok(file) = std::fs::File::open(path) {
                let mut bytes = Vec::new();
                if file.take(MAX_BYTES as u64 + 1).read_to_end(&mut bytes).is_ok() {
                    if let Ok(pack) = Self::decode(&bytes, &target) {
                        return Ok(pack);
                    }
                }
                eprintln!("Ignoring incompatible Raptor Drive training output");
            }
        }
        Self::train(target, tok, "")
    }
    pub fn train(target: Target, tok: &Tokenizer, examples: &str) -> Result<Self, String> {
        if examples.len() > 65536 {
            return Err("Additional examples exceed 64 KiB".into());
        }
        let mut sequences = Vec::new();
        for line in CORPUS.lines() {
            let (_, code) = line.split_once('|').expect("coding corpus");
            let code = code.replace(r"\\n", "\0").replace(r"\n", "\n").replace('\0', r"\n");
            for name in ["items", "records", "values", "orders"] {
                sequences.push(tok.encode(&code.replace("NAME", name), false, false));
            }
        }
        // Limit each training unit before tokenization, even for unbroken input.
        if examples.lines().any(|line| line.len() > 4096) {
            return Err("Keep each example line below 4097 bytes".into());
        }
        for line in examples.lines().filter(|s| !s.trim().is_empty()) {
            sequences.push(tok.encode(line, false, false));
        }
        Self::fit(target, &sequences)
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
            (2, Some(caps)) => {
                pack.profiles.len() == pack.rules.len()
                    && caps.iter().all(|x| (1..=5).contains(x))
                    && pack.profiles.iter().all(|&x| domains::valid_profile(x))
            }
            _ => false,
        };
        if !valid_format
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

#[derive(Clone, Debug, Serialize)]
pub struct Stats {
    pub version: &'static str,
    pub pack_version: Option<&'static str>,
    pub family: &'static str,
    pub source: &'static str,
    pub rules: usize,
    pub proposed: u64,
    pub accepted: u64,
}

impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Raptor Drive v{}", self.version)?;
        if let Some(version) = self.pack_version {
            write!(f, " · pack v{version}")?;
        }
        write!(f, " · {} {} coding drafter, {} rules", self.source, self.family, self.rules)
    }
}

pub(crate) struct Drafter {
    pub target: Target,
    pub stats: Stats,
    pub digest: Option<String>,
    rules: HashMap<Vec<u32>, Vec<u32>>,
    domains: domains::Tables,
    caps: Option<[u8; 4]>,
    pub estimated_bytes: u64,
}

impl Drafter {
    pub fn new(pack: Pack, source: &'static str) -> Self {
        let mut domains = domains::Tables::default();
        let count = pack.rules.len();
        let hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&pack).expect("serializable pack")));
        let pack_version = pack_version(&hash);
        let digest = std::env::var("RAPTOR_MEASURE").is_ok_and(|v| v == "1").then_some(hash);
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
            .sum::<usize>() as u64;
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
            stats,
            domains,
            caps: pack.caps,
            rules,
            estimated_bytes,
        }
    }

    // Reserve native MTP's first few proposals for calibration. Only compete
    // when it is missing frequently. Exclude all lookup/pack tokens from this ratio.
    pub fn propose(&self, tokens: &[u32], cap: usize, native: Option<(usize, usize)>) -> Option<Vec<u32>> {
        if cap < 2 || tokens.len() < self.target.min_match() {
            return None;
        }
        if native.is_some_and(|(hits, trials)| trials < 4 || hits * 4 >= trials * 3) {
            return None;
        }
        let prediction = (self.target.min_match()..=ORDER.min(tokens.len()))
            .rev()
            .find_map(|n| self.rules.get(&tokens[tokens.len() - n..]))?;
        // The baseline already handles repeats. Only search on an actual rule hit.
        // A repeated suffix alone must never be reported as a pack prediction.
        if crate::lookup::lookup_draft(tokens, 1).1 != 0 {
            return None;
        }
        let take = cap.min(prediction.len());
        (take >= 2).then(|| prediction[..take].to_vec())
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
