//! Target-specific training. A family gets at most one vote per prefix, including
//! when the same task appears with different literals, spelling or formatting.
use super::*;
use std::collections::HashSet;

#[cfg(not(feature = "blood"))]
pub(super) type Tables = HashMap<u8, HashMap<Vec<u32>, Vec<u32>>>;
const LENGTHS: [usize; 8] = [2, 3, 4, 5, 6, 8, 12, 16];
const TEMPLATES: [&str; 4] = [
    CORPUS,
    include_str!("extended.txt"),
    include_str!("actions.txt"),
    include_str!("refine.txt"),
];

pub struct Trace {
    pub family: String,
    pub domain: String,
    pub prompt: String,
    pub tokens: Vec<u32>,
    pub prompt_tokens: Vec<u32>,
}

fn domain(name: &str) -> Option<u8> {
    Some(match name {
        "code" => 1,
        "agent" => 2,
        "cli" => 3,
        "website" => 4,
        _ => return None,
    })
}
fn parent(id: u8) -> u8 {
    if id < 10 {
        id
    } else {
        id / 10
    }
}
pub(super) fn valid_profile(id: u8) -> bool {
    matches!(id,0..=4|11..=19|21..=22|31..=36|41..=42)
}

// Use only information available before generation. Never route with test labels.
#[cfg(feature = "blood")]
fn classify(text: &str) -> u8 {
    unsafe extern "C" {
        fn raptor_drive_profile(bytes: *const u8, len: usize) -> u8;
    }
    crate::blood::checked(unsafe { raptor_drive_profile(text.as_ptr(), text.len()) })
}

#[cfg(not(feature = "blood"))]
fn classify(text: &str) -> u8 {
    let lower = text.to_ascii_lowercase();
    let has = |keys: &[&str]| keys.iter().any(|k| lower.contains(k));
    if has(&["playwright", "page.getby", "page.locator"]) {
        41
    } else if has(&["browser_", "snapshot", "browser ", "website", "webpage", "ref=e"]) {
        42
    } else if has(&["powershell", "pwsh", "get-childitem", "get-process"]) {
        31
    } else if has(&["cmd.exe", "batch file", "windows cmd"]) {
        32
    } else if has(&["git ", "git command"]) {
        33
    } else if has(&["jq ", "jq filter"]) {
        34
    } else if has(&["bash", "zsh", "shell command", "shell script"]) {
        35
    } else if has(&["docker ", "kubectl "]) {
        36
    } else if has(&[
        "tool_call",
        "tool call",
        "arguments",
        "jsonrpc",
        "function call",
        "json ",
        "agent ",
        "tool_use",
    ]) {
        if has(&["xml", "<function="]) {
            22
        } else {
            21
        }
    } else if has(&["typescript", "tsx"]) {
        11
    } else if has(&["javascript", "node.js", "react "]) {
        12
    } else if has(&["python", "def "]) {
        13
    } else if has(&["rust", "fn "]) {
        14
    } else if has(&["sql"]) {
        15
    } else if has(&["c++"]) {
        16
    } else if has(&["c#"]) {
        17
    } else if has(&["go ", "golang"]) {
        18
    } else if has(&["html", "css"]) {
        19
    } else if has(&["command line", "cli ", "terminal "]) {
        3
    } else {
        1
    }
}

fn template_profile(name: &str, body: &str) -> u8 {
    match name {
        "Browser" => {
            if body.starts_with('{') {
                42
            } else {
                41
            }
        }
        "Agent" | "Computer" => {
            if body.starts_with('<') {
                22
            } else {
                21
            }
        }
        "Desktop" => classify(body),
        "Batch" => 32,
        "Go" => 18,
        "Nushell" => 35,
        _ => classify(name),
    }
}
struct Example {
    family: usize,
    profile: u8,
    ids: Vec<u32>,
}

fn examples(tok: &Tokenizer, train: &[Trace]) -> Vec<Example> {
    let mut result = Vec::new();
    for (family, line) in TEMPLATES.iter().flat_map(|text| text.lines()).enumerate() {
        let (name, body) = line.split_once('|').expect("bundled template");
        let body = body.replace(r"\\n", "\0").replace(r"\n", "\n").replace('\0', r"\n");
        let profile = template_profile(name, &body);
        if name == "Desktop" && profile == 1 {
            continue;
        }
        for ident in ["items", "records", "values", "orders"] {
            result.push(Example {
                family,
                profile,
                ids: tok.encode(&body.replace("NAME", ident), false, false),
            });
            if !body.contains("NAME") {
                break;
            }
        }
    }
    let mut families = HashMap::new();
    for t in train {
        let next = families.len() + 10_000;
        let family = *families.entry(&t.family).or_insert(next);
        let id = classify(&t.prompt);
        let expected = domain(&t.domain).unwrap();
        let profile = if parent(id) == expected { id } else { expected };
        result.push(Example {
            family,
            profile,
            ids: t.tokens.clone(),
        });
    }
    result
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[derive(Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Rule {
    rank: std::cmp::Reverse<usize>,
    profile: u8,
    key: Vec<u32>,
    value: Vec<u32>,
}

type Observation<'a> = (u8, &'a [u32], usize, &'a [u32]);

// Within-family disagreement shortens its vote. Across families require
// support for the *whole* prefix; never concatenate unrelated transitions.
#[cfg(feature = "blood")]
fn vote(obs: &[Observation<'_>], moe: bool, broad: bool) -> Option<Rule> {
    #[repr(C)]
    struct FamilyVote {
        family: usize,
        start: usize,
        count: usize,
    }
    unsafe extern "C" {
        fn raptor_drive_vote(
            rows: *mut FamilyVote,
            n: usize,
            arena: *const u32,
            len: usize,
            profile: u8,
            width: usize,
            threshold: usize,
            broad: bool,
            start: &mut usize,
            count: &mut usize,
        ) -> usize;
    }
    let &(profile, key, _, _) = obs.first()?;
    let mut arena = Vec::with_capacity(obs.len() * 5);
    let mut rows = Vec::with_capacity(obs.len());
    for &(_, _, family, tail) in obs {
        rows.push(FamilyVote {
            family,
            start: arena.len(),
            count: tail.len(),
        });
        arena.extend_from_slice(tail);
    }
    let (mut start, mut count) = (0, 0);
    let rank = crate::blood::checked(unsafe {
        raptor_drive_vote(
            rows.as_mut_ptr(),
            rows.len(),
            arena.as_ptr(),
            arena.len(),
            profile,
            key.len(),
            if moe { 95 } else { 90 },
            broad,
            &mut start,
            &mut count,
        )
    });
    (rank != 0).then(|| Rule {
        rank: std::cmp::Reverse(rank),
        profile,
        key: key.to_vec(),
        value: arena[start..][..count].to_vec(),
    })
}

#[cfg(not(feature = "blood"))]
fn vote(obs: &[Observation<'_>], moe: bool, broad: bool) -> Option<Rule> {
    vote_reference(obs, moe, broad)
}

#[cfg(any(test, not(feature = "blood")))]
fn vote_reference(obs: &[Observation<'_>], moe: bool, broad: bool) -> Option<Rule> {
    let (profile, key, _, _) = obs[0];
    let mut votes = Vec::new();
    for family in obs.chunk_by(|a, b| a.2 == b.2) {
        let mut prefix = family[0].3;
        for row in &family[1..] {
            prefix = &prefix[..common(prefix, row.3)];
        }
        votes.push(prefix);
    }
    let total = votes.len();
    let minimum = match (profile, key.len()) {
        (0, _) => 4,
        (_, 2) if broad => 2,
        (11.., 3..) if broad => 1,
        (_, 3..=4) if broad => 2,
        (_, 5..) if broad => 1,
        (_, 2) => 5,
        (_, 3..=4) => 3,
        (_, 5..=7) => 2,
        _ => 1,
    };
    if total < minimum {
        return None;
    }
    let threshold = if moe { 95 } else { 90 };
    // A majority prefix must contain the lexicographic median.
    votes.sort_unstable();
    let median = votes[total / 2];
    let limit = if total == 1 && key.len() < 8 {
        1
    } else if total == 1 {
        2
    } else if total < 4 {
        3
    } else {
        5
    };
    let mut len = 0;
    for depth in 1..=median.len().min(limit) {
        let count = votes.iter().filter(|v| v.starts_with(&median[..depth])).count();
        if count * 100 < total * threshold {
            break;
        }
        len = depth;
    }
    if len == 0 {
        return None;
    }
    Some(Rule {
        rank: std::cmp::Reverse(if broad && profile != 0 {
            // Prefer reusable short matches to memorized full sequences.
            total * 64 + (16 - key.len()) * 3 + len
        } else {
            total * len * 32 + key.len()
        }),
        profile,
        key: key.to_vec(),
        value: median[..len].to_vec(),
    })
}

fn fit(examples: &[Example], moe: bool, broad: bool) -> Vec<Rule> {
    let mut rules = Vec::new();
    // Bound peak memory to one order and one routing level at a time.
    for n in LENGTHS {
        for level in 0..=2 {
            if level == 0 && n > 5 {
                continue;
            }
            let mut obs = Vec::new();
            for e in examples {
                let p = match level {
                    0 => 0,
                    1 => parent(e.profile),
                    _ if e.profile < 10 => continue,
                    _ => e.profile,
                };
                for pos in n..e.ids.len() {
                    obs.push((p, &e.ids[pos - n..pos], e.family, &e.ids[pos..(pos + 5).min(e.ids.len())]));
                }
            }
            obs.sort_unstable_by_key(|o| (o.0, o.1, o.2));
            for group in obs.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
                if let Some(rule) = vote(group, moe, broad) {
                    rules.push(rule)
                }
            }
            rules.sort_unstable();
            // Per-domain budgets keep a selected table identical to its replay
            // even when other domains choose a different policy.
            let mut used = [0usize; 5];
            rules.retain(|r| {
                let i = usize::from(parent(r.profile));
                used[i] += 1;
                used[i] <= if i == 0 { 1600 } else { (MAX_RULES - 1600) / 4 }
            });
        }
    }
    rules
}

#[derive(Serialize, Default, Clone, Copy, Debug)]
pub struct Replay {
    pub proposed: usize,
    pub accepted: usize,
    pub hits: usize,
    pub cases: usize,
    pub first_misses: usize,
    pub attempts: usize,
}
#[derive(Serialize)]
pub struct Calibration {
    pub broad: [bool; 4],
    pub conservative: Trial,
    pub coverage: Trial,
    pub caps: [u8; 4],
}
#[derive(Serialize)]
pub struct Trial {
    pub caps: [u8; 4],
    pub per_domain: [[Replay; 5]; 4],
    pub families: usize,
}
impl Replay {
    fn prefer(self, old: Self, base: Self) -> bool {
        if self.proposed == 0 || self.accepted * 4 < base.accepted * 3 || self.hits * 4 < base.hits * 3 {
            return false;
        }
        let score = |s: Self| {
            (
                s.proposed >= 32 && s.accepted * 10 >= 9 * s.proposed,
                s.accepted as i64 - 3 * (s.proposed - s.accepted) as i64,
                s.accepted,
            )
        };
        score(self) > score(old)
    }
}

impl Pack {
    pub fn learn(target: Target, tok: &Tokenizer, train: &[Trace], dev: &[Trace]) -> Result<(Self, Calibration), String> {
        let families: HashSet<_> = train.iter().map(|x| &x.family).collect();
        if dev.iter().any(|x| families.contains(&x.family)) {
            return Err("Overlapping train/development family".into());
        }
        if train.iter().chain(dev).any(|x| {
            domain(&x.domain).is_none()
                || x.family.is_empty()
                || x.tokens.is_empty()
                || x.tokens.iter().any(|&id| id as usize >= target.vocab)
        }) {
            return Err("Invalid training trace".into());
        }
        let rows = examples(tok, train);
        let (mut small, conservative) = Self::trial(target.clone(), tok, &rows, dev, families.len(), false);
        let (large, coverage) = Self::trial(target, tok, &rows, dev, families.len(), true);
        let mut broad = [false; 4];
        let mut caps = conservative.caps;
        for i in 0..4 {
            let old = conservative.per_domain[i][usize::from(conservative.caps[i] - 1)];
            let new = coverage.per_domain[i][usize::from(coverage.caps[i] - 1)];
            if new.prefer(old, old) || (old.proposed == 0 && new.proposed == 0) {
                broad[i] = true;
                caps[i] = coverage.caps[i];
            }
        }
        let mut rules = Vec::new();
        let mut profiles = Vec::new();
        for (is_broad, ids, entries) in [(false, small.profiles, small.rules), (true, large.profiles, large.rules)] {
            for (p, rule) in ids.into_iter().zip(entries) {
                let choose = p != 0 && broad[usize::from(parent(p) - 1)];
                if choose == is_broad {
                    profiles.push(p);
                    rules.push(rule)
                }
            }
        }
        small.rules = rules;
        small.profiles = profiles;
        small.caps = Some(caps);
        Self::decode(&serde_json::to_vec(&small).map_err(|e| e.to_string())?, &small.target)?;
        Ok((
            small,
            Calibration {
                broad,
                conservative,
                coverage,
                caps,
            },
        ))
    }

    fn trial(target: Target, tok: &Tokenizer, rows: &[Example], dev: &[Trace], families: usize, broad: bool) -> (Self, Trial) {
        let ranked = fit(rows, target.moe, broad);
        let mut pack = Pack {
            version: 2,
            template_sha256: Self::template_hash(tok),
            target,
            profiles: Vec::new(),
            rules: Vec::new(),
            caps: Some([5; 4]),
        };
        for rule in ranked {
            pack.profiles.push(rule.profile);
            pack.rules.push((rule.key, rule.value));
        }
        let d = Drafter::new(pack.clone(), "development");
        let mut calibration = Trial {
            caps: [5; 4],
            per_domain: Default::default(),
            families,
        };
        for trace in dev {
            let route = Route::new(&trace.prompt, tok);
            let index = usize::from(parent(route.profile) - 1);
            for (i, score) in calibration.per_domain[index].iter_mut().enumerate() {
                let before = score.proposed;
                let mut pos = 1;
                let mut history = trace.prompt_tokens.clone();
                history.push(trace.tokens[0]);
                while pos < trace.tokens.len() {
                    let mut kept = 0;
                    if let Some(pred) = d.predict(&history, &route, (i + 1).min(trace.tokens.len() - pos), tok) {
                        kept = common(&pred, &trace.tokens[pos..]);
                        score.proposed += pred.len();
                        score.accepted += kept;
                        score.first_misses += usize::from(kept == 0);
                        score.attempts += 1;
                    }
                    let next = (pos + kept + 1).min(trace.tokens.len());
                    history.extend_from_slice(&trace.tokens[pos..next]);
                    pos = next;
                }
                score.cases += 1;
                score.hits += usize::from(before < score.proposed);
            }
        }
        for (i, scores) in calibration.per_domain.iter().enumerate() {
            let mut best = 4;
            for j in 0..4 {
                if scores[j].prefer(scores[best], scores[4]) {
                    best = j
                }
            }
            calibration.caps[i] = (best + 1) as u8;
        }
        pack.caps = Some(calibration.caps);
        (pack, calibration)
    }
}

pub(crate) struct Route {
    profile: u8,
    #[cfg(not(feature = "blood"))]
    bindings: Vec<(Vec<u32>, Vec<u32>)>,
    #[cfg(feature = "blood")]
    hints: drive::Hints,
}

impl Route {
    pub(crate) fn new(prompt: &str, tok: &Tokenizer) -> Self {
        let recent = ["<|im_start|>user", "<|start_header_id|>user", "<|user|>"]
            .iter()
            .fold(prompt, |s, marker| s.rsplit(marker).next().unwrap_or(s));
        let start = recent.char_indices().rev().nth(4095).map_or(0, |(i, _)| i);
        let text = &recent[start..];
        let profile = classify(text);
        let mut values = BTreeMap::<&str, HashSet<&str>>::new();
        for word in text.split_whitespace() {
            let word = word.trim_matches(['\x60', '"', ',', '[', ']', '(', ')', ';']);
            if let Some((key, value)) = word.split_once('=') {
                if !key.is_empty() && key.len() <= 32 && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                    values.entry(key).or_default().insert(value.trim_matches('"'));
                }
            }
            if word.starts_with("https://") || word.starts_with("http://") {
                values.entry("url").or_default().insert(word);
            }
            if word.starts_with("./") || word.starts_with('/') || word.contains(":\\") {
                values.entry("path").or_default().insert(word);
            }
        }
        let mut bindings = Vec::new();
        // Encode on both sides of a join. A value may merge with a preceding
        // delimiter, in which case there is no safe token boundary to use.
        let mut bind = |prefix: &str, full: &str| {
            let ids = tok.encode(prefix, false, false);
            let complete = tok.encode(full, false, false);
            if ids.len() >= 2 && complete.starts_with(&ids) && complete.len() > ids.len() {
                bindings.push((ids.clone(), complete[ids.len()..].to_vec()));
            }
        };
        // Ground tool names in an unambiguous call signature, never in a
        // stored sample name. Each prefix is tokenized with its own spacing.
        if matches!(parent(profile), 2 | 4) {
            let names: HashSet<_> = text
                .split_whitespace()
                .filter_map(|word| {
                    let name = word.split_once('(')?.0;
                    (name.contains('_') && name.len() <= 80 && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')).then_some(name)
                })
                .collect();
            if names.len() == 1 {
                let name = names.into_iter().next().unwrap();
                for gap in ["", " "] {
                    let prefix = format!("{{\"name\":{gap}\"");
                    bind(&prefix, &format!("{prefix}{name}\",{gap}\"arguments\":{gap}{{"));
                }
                bind("<tool_call>\n<function=", &format!("<tool_call>\n<function={name}>\n"));
            }
        }
        for (key, set) in values.into_iter().filter(|(_, v)| v.len() == 1).take(16) {
            let value = set.into_iter().next().unwrap();
            if value.is_empty() || value.len() > 256 {
                continue;
            }
            let quoted = serde_json::to_string(value).unwrap();
            for sep in [":", ": "] {
                for opening in ["", "{", ",", " "] {
                    let prefix = format!("{opening}\"{key}\"{sep}\"");
                    bind(&prefix, &format!("{opening}\"{key}\"{sep}{quoted}"));
                }
            }
            bind(&format!("<parameter={key}>\n"), &format!("<parameter={key}>\n{value}"));
            if key == "path" && parent(profile) == 3 {
                for flag in [" -LiteralPath ", " -Path ", " --file "] {
                    bind(flag, &format!("{flag}{value}"));
                }
            }
            if matches!(key, "function" | "identifier") && parent(profile) == 1 {
                for stem in ["def ", "fn ", "function ", "func "] {
                    bind(stem, &format!("{stem}{value}"));
                }
            }
        }
        Self {
            profile,
            #[cfg(not(feature = "blood"))]
            bindings,
            #[cfg(feature = "blood")]
            hints: drive::Hints {
                profile,
                bindings: drive::Table::new(&bindings, &[], false),
                eog: tok.eog_ids().collect(),
            },
        }
    }
}

// A lightweight delimiter check for code. Ignore quoted delimiters and
// allow unmatched closes when the opening may predate the bounded window.
#[cfg(any(test, not(feature = "blood")))]
#[derive(Default, Clone)]
struct Syntax {
    closing: Vec<u8>,
    quote: Option<u8>,
    escape: bool,
}

#[cfg(any(test, not(feature = "blood")))]
impl Syntax {
    fn feed(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if let Some(q) = self.quote {
                if self.escape {
                    self.escape = false
                } else if b == b'\\' {
                    self.escape = true
                } else if b == q || b == b'\n' {
                    self.quote = None
                }
            } else {
                match b {
                    b'"' | b'\'' | b'\x60' => self.quote = Some(b),
                    b'(' => self.closing.push(b')'),
                    b'[' => self.closing.push(b']'),
                    b'{' => self.closing.push(b'}'),
                    b')' | b']' | b'}' if self.closing.pop().is_some_and(|expected| expected != b) => return false,
                    _ => (),
                }
            }
        }
        true
    }
}

#[cfg(any(test, not(feature = "blood")))]
fn local(tokens: &[u32], cap: usize) -> Option<Vec<u32>> {
    let t = &tokens[tokens.len().saturating_sub(4096)..];
    for n in [12, 8, 5] {
        if t.len() < 2 * n + 1 {
            continue;
        }
        let (past, key) = t.split_at(t.len() - n);
        let mut matches = past[..past.len() - 1]
            .windows(n)
            .enumerate()
            .rev()
            .filter(|(_, s)| *s == key)
            .map(|(i, _)| &past[i + n..]);
        let Some(first) = matches.next() else { continue };
        let mut len = cap.min(first.len());
        let mut count = 1;
        for other in matches.take(7) {
            len = common(&first[..len], other);
            count += 1;
        }
        if n >= 8 || count >= 2 {
            return (len > 0).then(|| first[..len].to_vec());
        }
    }
    None
}

impl Drafter {
    pub(crate) fn route(&self, prompt: &str, tok: &Tokenizer) -> Option<Route> {
        self.caps.map(|_| Route::new(prompt, tok))
    }
    pub(crate) fn predict(&self, tokens: &[u32], route: &Route, cap: usize, tok: &Tokenizer) -> Option<Vec<u32>> {
        self.predict_attributed(tokens, route, cap, tok).map(|proposal| proposal.tokens)
    }
    #[cfg(feature = "blood")]
    pub(crate) fn predict_attributed(&self, tokens: &[u32], route: &Route, cap: usize, tok: &Tokenizer) -> Option<policy::Proposal> {
        self.index
            .predict(tokens, &route.hints, self.caps.as_ref()?, cap, tok.token_bytes_table())
    }

    #[cfg(not(feature = "blood"))]
    pub(crate) fn predict_attributed(&self, tokens: &[u32], route: &Route, cap: usize, tok: &Tokenizer) -> Option<policy::Proposal> {
        let domain = parent(route.profile);
        let cap = cap.min(self.caps?[usize::from(domain - 1)] as usize);
        let mut seen_tokens: Option<HashSet<u32>> = None;
        if cap == 0 {
            return None;
        }
        for (k, v) in &route.bindings {
            if tokens.ends_with(k) {
                return Some(policy::Proposal {
                    tokens: v[..v.len().min(cap)].to_vec(),
                    attribution: policy::Attribution {
                        route_profile: route.profile,
                        matched_profile: domain,
                        rule_id: None,
                        kind: policy::RouteKind::Binding,
                    },
                });
            }
        }
        if let Some(pred) = local(tokens, cap) {
            return Some(policy::Proposal {
                tokens: pred,
                attribution: policy::Attribution {
                    route_profile: route.profile,
                    matched_profile: domain,
                    rule_id: None,
                    kind: policy::RouteKind::Local,
                },
            });
        }
        for &n in LENGTHS.iter().rev().filter(|&&n| n <= tokens.len()) {
            let key = &tokens[tokens.len() - n..];
            for id in [route.profile, domain, 0] {
                let Some(ids) = self.domains.get(&id).and_then(|m| m.get(key)) else {
                    continue;
                };
                let mut out = Vec::new();
                let mut syntax = Syntax::default();
                if domain == 1 {
                    for &id in &tokens[tokens.len().saturating_sub(96)..] {
                        if !syntax.feed(tok.token_bytes_ref(id)) {
                            syntax = Syntax::default()
                        }
                    }
                }
                for &token in ids.iter().take(cap) {
                    let bytes = tok.token_bytes_ref(token);
                    if tok.is_eog(token) || bytes.is_empty() || (domain == 1 && !syntax.feed(bytes)) {
                        break;
                    }
                    if bytes.iter().any(u8::is_ascii_digit)
                        && !seen_tokens.get_or_insert_with(|| tokens.iter().copied().collect()).contains(&token)
                    {
                        break;
                    }
                    out.push(token);
                    if matches!(domain, 2 | 4) && (bytes.ends_with(b"\":\"") || bytes.ends_with(b": \"") || bytes.ends_with(b"=\"")) {
                        break;
                    }
                }
                return (!out.is_empty()).then(|| policy::Proposal {
                    tokens: out,
                    attribution: policy::Attribution {
                        route_profile: route.profile,
                        matched_profile: id,
                        rule_id: self.rule_ids.get(&id).and_then(|ids| ids.get(key)).copied(),
                        kind: policy::RouteKind::Rule,
                    },
                });
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "blood")]
    #[test]
    fn blood_votes_match_rust_over_family_disagreement_and_thresholds() {
        let key = [7; 16];
        for profile in [0, 1, 13] {
            for n in LENGTHS {
                for families in [1, 2, 3, 4, 5, 9, 10, 19, 20] {
                    let mut obs: Vec<Observation<'_>> = Vec::new();
                    for f in 0..families {
                        obs.push((profile, &key[..n], f, &[1, 2, 3, 4, 5]));
                        if f == 0 {
                            obs.push((profile, &key[..n], f, &[1, 2, 4]));
                        }
                    }
                    for broad in [false, true] {
                        for moe in [false, true] {
                            assert_eq!(vote(&obs, moe, broad), vote_reference(&obs, moe, broad));
                        }
                    }
                    obs.push((profile, &key[..n], families - 1, &[9]));
                    assert_eq!(vote(&obs, false, true), vote_reference(&obs, false, true));
                }
            }
        }
    }

    #[test]
    fn family_votes_and_prefix_boundaries() {
        let key = &[1, 2, 3, 4, 5][..];
        let mut obs: Vec<Observation<'_>> = vec![(1, key, 1, &[4, 5, 6]), (1, key, 1, &[4, 5, 7])];
        assert!(vote(&obs, false, false).is_none());
        obs.push((1, key, 2, &[4, 5, 8]));
        assert_eq!(vote(&obs, false, false).unwrap().value, vec![4, 5]);
        obs.push((1, key, 3, &[9]));
        assert!(vote(&obs, true, false).is_none());
    }
    #[cfg(feature = "blood")]
    #[test]
    fn blood_local_agreement_matches_history_search() {
        let table = drive::Table::new(&[], &[], true);
        let hints = drive::Hints {
            profile: 13,
            bindings: drive::Table::new(&[], &[], false),
            eog: Vec::new(),
        };
        for width in [5, 8, 12] {
            let key: Vec<_> = (0..width).collect();
            for repeats in [0, 1, 2, 8, 9] {
                for gap in [0, 4050, 4096] {
                    let mut tokens = Vec::new();
                    for occurrence in 0..repeats {
                        tokens.extend(&key);
                        tokens.extend([100, 200 + occurrence, 300]);
                    }
                    tokens.resize(tokens.len() + gap, 60);
                    tokens.extend(&key);
                    for cap in 0..=5 {
                        let result = table.predict(&tokens, &hints, &[5; 4], cap, (&[], &[]));
                        if let Some(p) = &result {
                            assert_eq!(p.attribution.kind, policy::RouteKind::Local);
                            assert_eq!(p.attribution.matched_profile, 1);
                        }
                        assert_eq!(result.map(|p| p.tokens), local(&tokens, cap));
                    }
                }
            }
        }
    }

    #[test]
    fn profiles_and_local_consensus() {
        assert_eq!(classify("Write a PowerShell command"), 31);
        assert_eq!(classify("call browser_click with JSON arguments"), 42);
        assert_eq!(classify("XML tool_call"), 22);
        assert_eq!(classify("Rust function"), 14);
        let seq = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 3, 1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(local(&seq, 5), Some(vec![9]));
        assert!(local(&seq[20..], 5).is_none());
    }
    #[test]
    fn short_singletons_are_limited_to_dialect_and_one_token() {
        let row: Observation<'_> = (13, &[1, 2, 3], 1, &[4, 5, 6]);
        assert!(vote(&[row], false, false).is_none());
        assert_eq!(vote(&[row], false, true).unwrap().value, vec![4]);
        assert!(vote(&[(0, row.1, row.2, row.3)], false, true).is_none());
    }
    #[test]
    fn code_delimiters_and_quotes() {
        let mut syntax = Syntax::default();
        assert!(syntax.feed(br#"call("}", arr["#));
        assert!(!syntax.clone().feed(b")"));
        assert!(syntax.feed(b"])"));
    }
    #[test]
    fn v2_requires_matching_profile_and_valid_limits() {
        let target = Target {
            arch: "fixture".into(),
            moe: false,
            vocab: 10,
            fingerprint: "test".into(),
        };
        let mut pack = Pack {
            version: 2,
            template_sha256: None,
            target: target.clone(),
            profiles: vec![13],
            caps: Some([1, 2, 3, 4]),
            rules: vec![(vec![1, 2], vec![4])],
        };
        let valid = |p: &Pack| Pack::decode(&serde_json::to_vec(p).unwrap(), &target).is_ok();
        assert!(valid(&pack));
        pack.caps = Some([1, 0, 2, 3]);
        assert!(!valid(&pack));
        pack.caps = Some([5; 4]);
        pack.profiles = vec![99];
        assert!(!valid(&pack));
        pack.profiles.clear();
        assert!(!valid(&pack));
    }

    #[test]
    fn pruning_retains_matching_profile_ordinals() {
        let target = Target {
            arch: "fixture".into(),
            moe: false,
            vocab: 20,
            fingerprint: "fixture".into(),
        };
        let pack = Pack {
            version: 2,
            target,
            template_sha256: None,
            profiles: vec![11, 21, 31],
            caps: Some([5; 4]),
            rules: vec![(vec![1, 2], vec![3]), (vec![4, 5], vec![6]), (vec![7, 8], vec![9])],
        };
        let pruned = pack.prune(&[1]).unwrap();
        assert_eq!(pruned.profiles, [11, 31]);
        assert_eq!(pruned.rules, [pack.rules[0].clone(), pack.rules[2].clone()]);
        assert!(pack.prune(&[3]).is_err());
        assert!(pack.prune(&[1, 1]).is_err());
        assert!(pack.prune(&[0, 1, 2]).is_err());
        assert_eq!(pack.rules.len(), 3);
    }
    #[test]
    fn rejection_penalties_cannot_reward_abstention() {
        let base = Replay {
            proposed: 100,
            accepted: 50,
            hits: 20,
            ..Default::default()
        };
        assert!(!Replay {
            proposed: 35,
            accepted: 35,
            ..base
        }
        .prefer(base, base));
        assert!(Replay {
            proposed: 50,
            accepted: 46,
            ..base
        }
        .prefer(base, base));
    }
}
