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
    let engine = version(ocak_engine::release_version()).ok_or("Invalid engine version")?;
    let mut offers = vec![];
    for item in catalog.packs {
        if &item.target != target
            || item.format != raptor::VERSION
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
    if Pack::decode(bytes, target)?.rules.len() != entry.rules {
        return Err("Drafter rule count mismatch".into());
    }
    Ok(())
}

pub(super) fn download(offers: &[Offer], requested: Option<&str>, target: &Target) -> Result<Vec<u8>, String> {
    let item = offers
        .iter()
        .find(|item| Some(item.sha256.as_str()) == requested)
        .ok_or("Check the catalog again and select a compatible version")?;
    let tag = format!("drafter-{}-v{}", item.id, item.version);
    let url = format!("https://github.com/pwoodman/RaptorLLM/releases/download/{tag}/{tag}.raptor");
    let bytes = get(&url, item.size)?;
    verify(&bytes, item, target)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn versions_are_numeric_and_cannot_change_urls() {
        assert!(version("1.10.0") > version("1.9.9"));
        for bad in ["../1", "01.2.3", "1.2", "1.2.3.4", "1.2.3?"] {
            assert_eq!(version(bad), None);
        }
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
