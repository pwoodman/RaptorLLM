//! One opt-in, bounded, restartable Qwen4 Vulkan text prefix.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;

use sha2::{Digest, Sha256};

const MAGIC: &[u8; 8] = b"RQ4SNAP1";
const HEADER: usize = 48;
const SEAL: usize = 32;
const MAX_BYTES: usize = 512 * 1024 * 1024;
pub(super) const MIN_TOKENS: usize = 4096;

pub(super) fn key(revision: &str) -> [u8; 32] {
    let mode = format!("{:?}", raptor_vk::kv_mode());
    let mut digest = Sha256::new();
    digest.update(revision.as_bytes());
    digest.update(mode.as_bytes());
    digest.update(option_env!("GITHUB_SHA").unwrap_or(env!("CARGO_PKG_VERSION")).as_bytes());
    digest.update(std::env::var("RAPTOR_VK_SPARSE_BT4").unwrap_or_default().as_bytes());
    digest.finalize().into()
}

pub(super) fn start(key: &[u8; 32], tokens: &[u32], state: &[u8], cache_bytes: usize) -> Option<Vec<u8>> {
    let n = u32::try_from(tokens.len()).ok()?;
    let state_len = u32::try_from(state.len()).ok()?;
    let encoded_tokens = bytemuck::cast_slice(tokens);
    let bytes = HEADER
        .checked_add(encoded_tokens.len())?
        .checked_add(state.len())?
        .checked_add(cache_bytes)?
        .checked_add(SEAL)?;
    if bytes > MAX_BYTES || tokens.len() < MIN_TOKENS {
        return None;
    }
    let mut out = Vec::with_capacity(bytes);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(key);
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&state_len.to_le_bytes());
    out.extend_from_slice(encoded_tokens);
    out.extend_from_slice(state);
    Some(out)
}

pub(super) struct Restored<'a> {
    pub tokens: usize,
    pub state: &'a [u8],
    pub cache: &'a [u8],
}

pub(super) fn decode<'a>(bytes: &'a [u8], key: &[u8; 32], prompt: &[u32]) -> Option<Restored<'a>> {
    if !(HEADER + SEAL..=MAX_BYTES).contains(&bytes.len()) || &bytes[..8] != MAGIC || &bytes[8..40] != key {
        return None;
    }
    let tokens = u32::from_le_bytes(bytes[40..44].try_into().ok()?) as usize;
    if tokens < MIN_TOKENS || tokens >= prompt.len() {
        return None;
    }
    let state_len = u32::from_le_bytes(bytes[44..48].try_into().ok()?) as usize;
    let state_at = HEADER.checked_add(tokens.checked_mul(4)?)?;
    let cache_at = state_at.checked_add(state_len)?;
    let seal_at = bytes.len() - SEAL;
    let expected: &[u8] = bytemuck::cast_slice(&prompt[..tokens]);
    if cache_at > seal_at || &bytes[HEADER..state_at] != expected {
        return None;
    }
    let digest = Sha256::digest(&bytes[..seal_at]);
    if digest[..] != bytes[seal_at..] {
        return None;
    }
    Some(Restored {
        tokens,
        state: &bytes[state_at..cache_at],
        cache: &bytes[cache_at..seal_at],
    })
}

fn check(control: Option<&crate::engine::RequestControl>) -> io::Result<()> {
    if let Some(control) = control {
        control.check().map_err(io::Error::other)?;
    }
    Ok(())
}

pub(super) fn read(
    dir: &Path,
    key: &[u8; 32],
    prompt: &[u32],
    control: Option<&crate::engine::RequestControl>,
) -> io::Result<Option<Vec<u8>>> {
    let source = dir.join("prefix.bin");
    let metadata = match fs::symlink_metadata(&source) {
        Ok(metadata) => metadata,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    if !metadata.is_file() {
        return Ok(None);
    }
    let mut file = File::open(source)?;
    let len = file.metadata()?.len();
    if !(HEADER as u64 + SEAL as u64..=MAX_BYTES as u64).contains(&len) {
        return Ok(None);
    }
    let mut header = [0; HEADER];
    file.read_exact(&mut header)?;
    if &header[..8] != MAGIC || &header[8..40] != key {
        return Ok(None);
    }
    let count = u32::from_le_bytes(header[40..44].try_into().unwrap()) as usize;
    if count < MIN_TOKENS || count >= prompt.len() || HEADER as u64 + count as u64 * 4 + SEAL as u64 > len {
        return Ok(None);
    }
    let mut bytes = header.to_vec();
    bytes.resize(HEADER + count * 4, 0);
    file.read_exact(&mut bytes[HEADER..])?;
    let expected: &[u8] = bytemuck::cast_slice(&prompt[..count]);
    if &bytes[HEADER..] != expected {
        return Ok(None);
    }
    check(control)?;
    let cache_at = bytes.len();
    bytes.resize(len as usize, 0);
    for chunk in bytes[cache_at..].chunks_mut(4 * 1024 * 1024) {
        check(control)?;
        file.read_exact(chunk)?;
    }
    Ok(Some(bytes))
}

pub(super) fn write(dir: &Path, bytes: &mut Vec<u8>, control: Option<&crate::engine::RequestControl>) -> io::Result<()> {
    if bytes.len() > MAX_BYTES - SEAL {
        return Err(io::Error::other("Qwen prefix exceeds the snapshot budget"));
    }
    fs::create_dir_all(dir)?;
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let lock = options.open(dir.join("prefix.lock"))?;
    lock.try_lock().map_err(io::Error::other)?;
    let dest = dir.join("prefix.bin");
    if dest.exists() {
        let mut magic = [0; MAGIC.len()];
        File::open(&dest)?.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::other("Qwen snapshot path contains an unrelated file"));
        }
    }
    let partial = dir.join("prefix.partial");
    let digest = Sha256::digest(&*bytes);
    bytes.extend_from_slice(&digest);
    if partial.exists() {
        let mut magic = Vec::with_capacity(MAGIC.len());
        File::open(&partial)?.take(MAGIC.len() as u64).read_to_end(&mut magic)?;
        if !MAGIC.starts_with(&magic) {
            return Err(io::Error::other("Qwen snapshot staging path contains an unrelated file"));
        }
        // An interrupted writer can leave an incomplete header before it reaches the atomic rename.
        fs::remove_file(&partial)?;
    }
    let mut temp = options.create_new(true).open(&partial)?;
    let write_result = bytes.chunks(4 * 1024 * 1024).try_for_each(|chunk| {
        check(control)?;
        temp.write_all(chunk)
    });
    let write_result = write_result.and_then(|()| temp.sync_all()).and_then(|()| check(control));
    drop(temp);
    let publish = write_result.and_then(|()| fs::rename(&partial, dest));
    if publish.is_err() {
        let _ = fs::remove_file(&partial);
    }
    publish
}

#[test]
fn prefix_rejects_wrong_identity_tokens_and_checksum() {
    let prefix = vec![42u32; MIN_TOKENS];
    let full = [&prefix[..], &[54]].concat();
    let key = [7; 32];
    assert!(start(&key, &prefix, b"state", MAX_BYTES).is_none());
    assert!(start(&key, &prefix, b"state", usize::MAX).is_none());
    let mut bytes = start(&key, &prefix, b"state", 5).unwrap();
    bytes.extend_from_slice(b"cache");
    let digest = Sha256::digest(&bytes);
    bytes.extend_from_slice(&digest);
    let decoded = decode(&bytes, &key, &full).unwrap();
    assert_eq!(
        (decoded.tokens, decoded.state, decoded.cache),
        (MIN_TOKENS, &b"state"[..], &b"cache"[..])
    );
    assert!(decode(&bytes, &[8; 32], &full).is_none());
    assert!(decode(&bytes, &key, &prefix).is_none());
    let mut changed = full.clone();
    changed[MIN_TOKENS - 1] = 43;
    assert!(decode(&bytes, &key, &changed).is_none());
    bytes[HEADER] ^= 1;
    assert!(decode(&bytes, &key, &full).is_none());
}

#[test]
fn cancelled_snapshot_preserves_the_last_completed_publication() {
    let dir = std::env::temp_dir().join(format!("raptor-qwen-prefix-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let prefix = vec![42u32; MIN_TOKENS];
    let prompt = [&prefix[..], &[54]].concat();
    let key = [7; 32];
    let mut first = start(&key, &prefix, b"first", 0).unwrap();
    write(&dir, &mut first, None).unwrap();
    let mut second = start(&key, &prefix, b"second", 0).unwrap();
    let stopped = crate::engine::RequestControl::default();
    stopped.cancel();
    assert!(write(&dir, &mut second, Some(&stopped)).is_err());
    assert!(!dir.join("prefix.partial").exists());
    assert_eq!(read(&dir, &key, &prompt, None).unwrap().unwrap(), first);
    let mut changed = prompt.clone();
    changed[0] = 0;
    assert!(read(&dir, &key, &changed, None).unwrap().is_none());
    let mut next = start(&key, &prefix, b"next", 0).unwrap();
    fs::write(dir.join("prefix.partial"), &MAGIC[..3]).unwrap();
    write(&dir, &mut next, None).unwrap();
    assert_eq!(read(&dir, &key, &prompt, None).unwrap().unwrap(), next);
    fs::remove_dir_all(dir).unwrap();
}
