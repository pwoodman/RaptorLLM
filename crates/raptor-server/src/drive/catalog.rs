//! GitHub is the trust root. The manifest cannot specify a host, file path or executable.
use super::*;
use serde::Serialize;

const INDEX: &str = "https://raw.githubusercontent.com/pwoodman/RaptorLLM/main/drive/catalog.json";

#[derive(Deserialize)]
struct Catalog {
    schema: u32,
    packs: Vec<Offer>,
}

#[derive(Deserialize, Serialize)]
pub(super) struct Offer {
    id: String,
    version: String,
    min_engine: String,
    format: u32,
    target: Target,
    sha256: String,
    size: usize,
    rules: usize,
    gpu: String,
    code: Measurement,
    audit: Measurement,
}

#[derive(Deserialize, Serialize)]
struct Measurement {
    baseline: f64,
    output: f64,
    accepted: u64,
    proposed: u64,
    matched: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Identity {
    version: String,
    format: u32,
    sha256: String,
    size: usize,
    rules: usize,
}

impl Identity {
    fn from_offer(offer: &Offer) -> Self {
        Self {
            version: offer.version.clone(),
            format: offer.format,
            sha256: offer.sha256.clone(),
            size: offer.size,
            rules: offer.rules,
        }
    }

    pub(super) fn validate(&self, bytes: &[u8], target: &Target) -> Result<&str, String> {
        if version(&self.version).is_none()
            || !matches!(self.format, raptor::VERSION | raptor::DOMAIN_VERSION)
            || self.sha256.len() != 64
            || !self.sha256.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || self.size != bytes.len()
            || format!("{:x}", Sha256::digest(bytes)) != self.sha256
        {
            return Err("Saved Drive release identity does not match the pack".into());
        }
        let pack = Pack::decode(bytes, target)?;
        if pack.version != self.format || pack.rules.len() != self.rules {
            return Err("Saved Drive release format or rule count does not match the pack".into());
        }
        Ok(&self.version)
    }
}

fn version(value: &str) -> Option<[u32; 3]> {
    let mut parts = value.split('.');
    let mut out = [0; 3];
    for item in &mut out {
        let part = parts.next()?;
        *item = part.parse().ok()?;
        if item.to_string() != part {
            return None;
        }
    }
    parts.next().is_none().then_some(out)
}

fn get(url: &str, limit: usize) -> Result<Vec<u8>, String> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(45)))
        .user_agent("RaptorLLM-Drive")
        .https_only(true)
        .build()
        .new_agent();
    let mut data = Vec::new();
    agent
        .get(url)
        .call()
        .map_err(|e| format!("GitHub request failed ({e}). Try again or build locally."))?
        .into_body()
        .into_reader()
        .take(limit as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|e| e.to_string())?;
    if data.len() > limit {
        return Err("GitHub response exceeds the allowed size".into());
    }
    Ok(data)
}

fn compatible(bytes: &[u8], target: &Target) -> Result<Vec<Offer>, String> {
    let catalog: Catalog = serde_json::from_slice(bytes).map_err(|_| "Unreadable drafter catalog")?;
    if catalog.schema != 1 {
        return Err("Update RaptorLLM to read this catalog".into());
    }
    let engine = version(raptor_engine::release_version()).ok_or("Invalid engine version")?;
    let mut offers = vec![];
    for item in catalog.packs {
        if &item.target != target
            || !matches!(item.format, raptor::VERSION | raptor::DOMAIN_VERSION)
            || version(&item.min_engine).ok_or("Invalid engine requirement")? > engine
        {
            continue;
        }
        if item.id.is_empty()
            || item.id.len() > 80
            || !item.id.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
            || version(&item.version).is_none()
            || !(1..=raptor::MAX_BYTES).contains(&item.size)
            || item.sha256.len() != 64
            || !item.sha256.bytes().all(|c| c.is_ascii_hexdigit())
        {
            return Err("Invalid drafter catalog entry".into());
        }
        offers.push(item);
    }
    offers.sort_by_key(|p| std::cmp::Reverse(version(&p.version)));
    Ok(offers)
}

pub(super) fn check(target: &Target) -> Result<Vec<Offer>, String> {
    compatible(&get(INDEX, 2 * 1024 * 1024)?, target)
}

fn verify(bytes: &[u8], entry: &Offer, target: &Target) -> Result<(), String> {
    if bytes.len() != entry.size || format!("{:x}", Sha256::digest(bytes)) != entry.sha256 {
        return Err("Drafter failed the size or SHA-256 check".into());
    }
    let pack = Pack::decode(bytes, target)?;
    if pack.version != entry.format {
        return Err("Drafter format does not match catalog".into());
    }
    if pack.rules.len() != entry.rules {
        return Err("Drafter rule count mismatch".into());
    }
    Ok(())
}

pub(super) fn download(offers: &[Offer], requested: Option<&str>, target: &Target) -> Result<(Vec<u8>, Identity), String> {
    download_with(offers, requested, target, get)
}

fn download_with(
    offers: &[Offer],
    requested: Option<&str>,
    target: &Target,
    fetch: impl FnOnce(&str, usize) -> Result<Vec<u8>, String>,
) -> Result<(Vec<u8>, Identity), String> {
    let item = offers
        .iter()
        .find(|item| Some(item.sha256.as_str()) == requested)
        .ok_or("Check the catalog again and select a compatible version")?;
    let tag = format!("drafter-{}-v{}", item.id, item.version);
    let url = format!("https://github.com/pwoodman/RaptorLLM/releases/download/{tag}/{tag}.raptor");
    let bytes = fetch(&url, item.size)?;
    verify(&bytes, item, target)?;
    Ok((bytes, Identity::from_offer(item)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_tokenizer(path: &Path) -> (Target, raptor_tok::Tokenizer) {
        fn text(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&3u64.to_le_bytes());
        for (key, value) in [("general.architecture", "llama"), ("tokenizer.ggml.model", "llama")] {
            text(&mut bytes, key);
            bytes.extend_from_slice(&8u32.to_le_bytes());
            text(&mut bytes, value);
        }
        text(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        let mut vocab = vec!["<unk>".to_owned(), "▁".into()];
        vocab.extend((33u8..=126).map(|b| char::from(b).to_string()));
        vocab.push("\n".into());
        bytes.extend_from_slice(&(vocab.len() as u64).to_le_bytes());
        for token in &vocab {
            text(&mut bytes, token);
        }
        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        fs::write(path, bytes).unwrap();
        let file = raptor_gguf::GgufFile::open(path).unwrap();
        let tok = raptor_tok::Tokenizer::from_gguf(&file).unwrap();
        let target = Target::identify(&file, &tok);
        (target, tok)
    }

    #[test]
    fn versions_are_numeric_and_cannot_change_urls() {
        assert!(version("1.10.0") > version("1.9.9"));
        for bad in ["../1", "01.2.3", "1.2", "1.2.3.4", "1.2.3?"] {
            assert_eq!(version(bad), None);
        }
    }

    #[test]
    fn v1_catalog_pack_obeys_current_engine_boundaries() {
        let current = raptor_engine::release_version();
        let [major, minor, patch] = version(current).unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../drive");
        let mut catalog: serde_json::Value = serde_json::from_slice(&fs::read(path.join("catalog.json")).unwrap()).unwrap();
        let entry = catalog["packs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["format"] == 1)
            .unwrap()
            .clone();
        let target: Target = serde_json::from_value(entry["target"].clone()).unwrap();
        let pack = fs::read(path.join(format!(
            "models/{}/{}/pack.raptor",
            entry["id"].as_str().unwrap(),
            entry["version"].as_str().unwrap()
        )))
        .unwrap();
        for minimum in ["1.1.0", "2.0.0", current] {
            let mut offer = entry.clone();
            offer["min_engine"] = minimum.into();
            catalog["packs"] = serde_json::json!([offer]);
            let offers = compatible(&serde_json::to_vec(&catalog).unwrap(), &target).unwrap();
            assert_eq!(offers.len(), 1);
            verify(&pack, &offers[0], &target).unwrap();
        }
        let mut offer = entry.clone();
        offer["min_engine"] = format!("{major}.{minor}.{}", patch + 1).into();
        catalog["packs"] = serde_json::json!([offer]);
        assert!(compatible(&serde_json::to_vec(&catalog).unwrap(), &target).unwrap().is_empty());
        let mut offer = entry;
        offer["format"] = u32::MAX.into();
        catalog["packs"] = serde_json::json!([offer]);
        assert!(compatible(&serde_json::to_vec(&catalog).unwrap(), &target).unwrap().is_empty());
    }

    #[test]
    fn v2_offer_is_accepted_and_format_must_match_bytes() {
        let target = Target {
            arch: "fixture".into(),
            moe: false,
            vocab: 16,
            fingerprint: "a".repeat(64),
        };
        let pack = serde_json::json!({
            "version": 2, "target": target, "profiles": [11], "caps": [1, 2, 3, 5],
            "rules": [[[1, 2], [3, 4]]]
        });
        let bytes = serde_json::to_vec(&pack).unwrap();
        let entry = serde_json::json!({
            "id": "fixture", "version": "1.0.0", "min_engine": "0.0.0", "format": 2,
            "target": target, "sha256": format!("{:x}", Sha256::digest(&bytes)),
            "size": bytes.len(), "rules": 1, "gpu": "fixture",
            "code": {"baseline": 1.0, "output": 1.0, "accepted": 0, "proposed": 0, "matched": true},
            "audit": {"baseline": 1.0, "output": 1.0, "accepted": 0, "proposed": 0, "matched": true}
        });
        let catalog = serde_json::to_vec(&serde_json::json!({"schema": 1, "packs": [entry]})).unwrap();
        let mut offers = compatible(&catalog, &target).unwrap();
        assert_eq!(offers.len(), 1);
        verify(&bytes, &offers[0], &target).unwrap();
        offers[0].format = 1;
        assert!(verify(&bytes, &offers[0], &target).is_err());
    }

    #[test]
    fn offline_download_persists_newer_release_and_restores_identity() {
        let dir = tempfile::tempdir().unwrap();
        let path = super::super::location(dir.path(), "fixture");
        let target = Target {
            arch: "fixture".into(),
            moe: false,
            vocab: 16,
            fingerprint: "a".repeat(64),
        };
        let pack = serde_json::json!({
            "version": 2, "target": target, "profiles": [11], "caps": [1, 2, 3, 5],
            "rules": [[[1, 2], [3, 4]]]
        });
        // Whitespace makes the actual asset hash differ from canonical reserialization.
        let bytes = serde_json::to_vec_pretty(&pack).unwrap();
        let sha = format!("{:x}", Sha256::digest(&bytes));
        assert_eq!(raptor::pack_version(&sha), None);
        let offer = serde_json::json!({
            "id": "fixture", "version": "9.8.7", "min_engine": "2.0.0", "format": 2,
            "target": target, "sha256": sha, "size": bytes.len(), "rules": 1, "gpu": "fixture",
            "code": {"baseline": 1.0, "output": 1.0, "accepted": 0, "proposed": 0, "matched": true},
            "audit": {"baseline": 1.0, "output": 1.0, "accepted": 0, "proposed": 0, "matched": true}
        });
        let catalog = serde_json::to_vec(&serde_json::json!({"schema": 1, "packs": [offer]})).unwrap();
        let offers = compatible(&catalog, &target).unwrap();
        let (downloaded, identity) = download_with(&offers, Some(&sha), &target, |url, limit| {
            assert!(url.ends_with("/drafter-fixture-v9.8.7/drafter-fixture-v9.8.7.raptor"));
            assert_eq!(limit, bytes.len());
            Ok(bytes.clone())
        })
        .unwrap();
        super::super::persist_record(&path, Action::Download, &downloaded, Some(&identity)).unwrap();
        let (source, restored, record) = super::super::read_record(&path).unwrap();
        assert_eq!(source, "github");
        assert_eq!(record.as_ref().unwrap().validate(&restored, &target).unwrap(), "9.8.7");
        let mut tampered = restored.clone();
        tampered.push(b' ');
        assert!(record.as_ref().unwrap().validate(&tampered, &target).is_err());
        let mut wrong = target.clone();
        wrong.fingerprint.push('x');
        assert!(record.as_ref().unwrap().validate(&restored, &wrong).is_err());
        let mut stale = serde_json::to_value(record.as_ref().unwrap()).unwrap();
        stale["format"] = 1.into();
        let stale: Identity = serde_json::from_value(stale).unwrap();
        assert!(stale.validate(&restored, &target).is_err());

        super::super::stage_candidate(&path.with_extension("candidate"), &downloaded).unwrap();
        super::super::persist_record(&path, Action::Download, &downloaded, Some(&stale)).unwrap();
        let invalid_record = fs::read(&path).unwrap();
        assert!(super::super::apply_candidate(&path, &target, None).is_err());
        assert_eq!(fs::read(&path).unwrap(), invalid_record);
        super::super::persist_record(&path, Action::Download, &downloaded, Some(&identity)).unwrap();
        super::super::apply_candidate(&path, &target, None).unwrap();
        assert!(super::super::read_record(&path).unwrap().2.is_none());
        super::super::revert_candidate(&path, &target, None).unwrap();
        let (_, restored, record) = super::super::read_record(&path).unwrap();
        assert_eq!(record.unwrap().validate(&restored, &target).unwrap(), "9.8.7");
        super::super::persist(&path, Action::Build, &restored).unwrap();
        assert!(super::super::read_record(&path).unwrap().2.is_none());
        assert!(download_with(&offers, Some(&sha), &target, |_, _| Ok(tampered)).is_err());
    }

    #[test]
    fn legacy_download_record_keeps_v1_version_and_reverts() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../drive");
        let catalog: Catalog = serde_json::from_slice(&fs::read(root.join("catalog.json")).unwrap()).unwrap();
        let entry = catalog.packs.into_iter().find(|item| item.format == 1).unwrap();
        let bytes = fs::read(root.join(format!("models/{}/{}/pack.raptor", entry.id, entry.version))).unwrap();
        verify(&bytes, &entry, &entry.target).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = super::super::location(dir.path(), "fixture");
        super::super::persist(&path, Action::Download, &bytes).unwrap();
        let (source, stored, identity) = super::super::read_record(&path).unwrap();
        assert_eq!(source, "github");
        assert!(identity.is_none());
        assert_eq!(
            raptor::pack_version(&format!("{:x}", Sha256::digest(&stored))),
            Some(entry.version.as_str())
        );
        super::super::stage_candidate(&path.with_extension("candidate"), &bytes).unwrap();
        super::super::apply_candidate(&path, &entry.target, None).unwrap();
        super::super::revert_candidate(&path, &entry.target, None).unwrap();
        let (source, restored, identity) = super::super::read_record(&path).unwrap();
        assert_eq!(source, "github");
        assert!(identity.is_none());
        assert_eq!(restored, bytes);
    }

    #[test]
    fn offline_v2_train_catalog_download_install() {
        let dir = tempfile::tempdir().unwrap();
        let (target, tok) = synthetic_tokenizer(&dir.path().join("tokenizer.gguf"));
        let text = "fn sample() {\n    return value;\n}\n";
        let ids = tok.encode(text, false, false);
        assert!(ids.len() > 16);
        let traces: Vec<_> = (0..3)
            .map(|i| Trace {
                family: format!("fixture-{i}"),
                domain: "code".into(),
                prompt: text.into(),
                tokens: ids.clone(),
                prompt_tokens: vec![],
            })
            .collect();
        let (trained, _) = Pack::learn(target.clone(), &tok, &traces, &[]).unwrap();
        let bytes = serde_json::to_vec(&trained).unwrap();
        assert_eq!(trained.version, 2);
        assert!(!trained.rules.is_empty());
        Pack::decode(&bytes, &target).unwrap();
        let sha = format!("{:x}", Sha256::digest(&bytes));
        let entry = serde_json::json!({
            "id": "synthetic", "version": "9.8.7", "min_engine": "2.0.0", "format": 2,
            "target": target, "sha256": sha, "size": bytes.len(), "rules": trained.rules.len(), "gpu": "synthetic",
            "code": {"baseline": 1.0, "output": 1.0, "accepted": 0, "proposed": 0, "matched": true},
            "audit": {"baseline": 1.0, "output": 1.0, "accepted": 0, "proposed": 0, "matched": true}
        });
        let catalog = serde_json::to_vec(&serde_json::json!({"schema": 1, "packs": [entry]})).unwrap();
        let offers = compatible(&catalog, &target).unwrap();
        let (downloaded, identity) = download_with(&offers, Some(&sha), &target, |_, _| Ok(bytes.clone())).unwrap();
        let path = super::super::location(dir.path(), "synthetic");
        super::super::persist_record(&path, Action::Download, &downloaded, Some(&identity)).unwrap();
        let (source, stored, record) = super::super::read_record(&path).unwrap();
        assert_eq!(source, "github");
        assert_eq!(record.unwrap().validate(&stored, &target).unwrap(), "9.8.7");
        assert_eq!(Pack::decode(&stored, &target).unwrap().version, 2);
        super::super::stage_candidate(&path.with_extension("candidate"), &stored).unwrap();
        super::super::apply_candidate(&path, &target, None).unwrap();
        assert_eq!(super::super::read_record(&path).unwrap().0, "local");
        super::super::revert_candidate(&path, &target, None).unwrap();
        let (_, restored, identity) = super::super::read_record(&path).unwrap();
        assert_eq!(identity.unwrap().validate(&restored, &target).unwrap(), "9.8.7");
    }

    #[test]
    fn catalog_matches_only_the_selected_target_and_verified_bytes() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../drive");
        let bytes = fs::read(path.join("catalog.json")).unwrap();
        let catalog: Catalog = serde_json::from_slice(&bytes).unwrap();
        assert!(!catalog.packs.is_empty());
        for entry in catalog.packs {
            let offers = compatible(&bytes, &entry.target).unwrap();
            assert!(offers.iter().all(|o| o.target == entry.target));
            assert!(download(&offers, Some("stale"), &entry.target).is_err());
            let mut pack = fs::read(path.join(format!("models/{}/{}/pack.raptor", entry.id, entry.version))).unwrap();
            verify(&pack, &entry, &entry.target).unwrap();
            assert_eq!(raptor::pack_version(&entry.sha256), Some(entry.version.as_str()));
            pack[0] ^= 1;
            assert!(verify(&pack, &entry, &entry.target).is_err());
        }
    }
}
