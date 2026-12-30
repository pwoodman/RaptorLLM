use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    path::PathBuf,
};
use uuid::Uuid;

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Key {
    pub label: String,
    pub secret: String,
}

pub(super) struct Keys {
    pub directory: PathBuf,
    pub entries: Vec<Key>,
    _lock: File,
}

pub(super) enum Change {
    Add(String, String),
    Rotate(usize),
    Revoke(usize),
}

fn generate() -> String {
    format!("rllm-{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple())
}

fn validate(keys: &[Key]) -> Result<()> {
    ensure!(keys.first().is_some_and(|k| k.label == "Default"), "Missing default API key.");
    for (i, key) in keys.iter().enumerate() {
        ensure!(
            !key.label.trim().is_empty() && key.label.len() <= 100 && !key.label.chars().any(char::is_control),
            "Enter a name of up to 100 bytes."
        );
        ensure!(
            !key.secret.is_empty() && key.secret.len() <= 512 && key.secret.bytes().all(|b| b.is_ascii_graphic()),
            "Use 1–512 printable ASCII characters without spaces for a custom key."
        );
        ensure!(
            !keys[..i]
                .iter()
                .any(|other| other.label.eq_ignore_ascii_case(&key.label) || other.secret == key.secret),
            "This name or API key is already in use."
        );
    }
    Ok(())
}

impl Keys {
    pub fn open(directory: PathBuf) -> Result<Self> {
        fs::create_dir_all(&directory)?;
        // Two desktop instances must not resurrect each other's revoked keys.
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(directory.join("api-keys.lock"))?;
        lock.try_lock()
            .context("API keys are in use. Close other RaptorLLM windows and retry.")?;
        let mut store = Self {
            directory,
            entries: Vec::new(),
            _lock: lock,
        };
        match File::open(store.directory.join("api-keys.json")) {
            Ok(file) => {
                store.entries = serde_json::from_reader(file)
                    .map_err(|_| anyhow::anyhow!("Cannot read api-keys.json. Check the file before retrying."))?;
                validate(&store.entries)?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                store.save(vec![Key {
                    label: "Default".into(),
                    secret: generate(),
                }])?;
            }
            Err(e) => return Err(e.into()),
        }
        Ok(store)
    }

    fn save(&mut self, next: Vec<Key>) -> Result<()> {
        validate(&next)?;
        let mut file = tempfile::NamedTempFile::new_in(&self.directory)?;
        serde_json::to_writer(&mut file, &next)?;
        file.as_file().sync_all()?;
        file.persist(self.directory.join("api-keys.json"))?;
        self.entries = next;
        Ok(())
    }

    pub fn change(&mut self, change: Change) -> Result<()> {
        let mut next = self.entries.clone();
        match change {
            Change::Add(label, secret) => next.push(Key {
                label: label.trim().into(),
                secret: if secret.is_empty() { generate() } else { secret },
            }),
            Change::Rotate(i) => next.get_mut(i).context("Unknown API key.")?.secret = generate(),
            Change::Revoke(i) => {
                ensure!(i != 0 && i < next.len(), "The default API key can only be rotated.");
                next.remove(i);
            }
        }
        self.save(next)
    }

    pub fn secrets(&self) -> Vec<String> {
        self.entries.iter().map(|k| k.secret.clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_persist_and_damaged_files_are_not_replaced() {
        let temp = tempfile::tempdir().unwrap();
        let open = || Keys::open(temp.path().into());
        let mut keys = open().unwrap();
        assert!(open().is_err());
        let original = keys.secrets();
        assert_eq!(original.len(), 1);
        let other = tempfile::tempdir().unwrap();
        assert_ne!(Keys::open(other.path().into()).unwrap().secrets(), original);
        assert!(keys.change(Change::Revoke(0)).is_err());
        keys.change(Change::Add("Team".into(), String::new())).unwrap();
        let saved = keys.secrets();
        assert!(keys.change(Change::Add(" team ".into(), String::new())).is_err());
        assert!(keys.change(Change::Add("Test".into(), saved[0].clone())).is_err());
        assert!(keys.change(Change::Add("Test".into(), "bad key".into())).is_err());
        drop(keys);
        let mut keys = open().unwrap();
        assert_eq!(keys.secrets(), saved);
        keys.change(Change::Rotate(0)).unwrap();
        assert_ne!(keys.secrets()[0], original[0]);
        assert_eq!(keys.secrets()[1], saved[1]);
        keys.change(Change::Revoke(1)).unwrap();
        let changed = keys.secrets();
        drop(keys);
        assert_eq!(open().unwrap().secrets(), changed);
        let path = temp.path().join("api-keys.json");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o077, 0);
        }
        fs::write(&path, "[]").unwrap();
        assert!(open().is_err());
        assert_eq!(fs::read_to_string(path).unwrap(), "[]");
    }
}
