use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    path::PathBuf,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Draft {
    pub id: String,
    pub model: String,
    pub input: String,
    pub system: String,
}

#[derive(Default, Serialize, Deserialize)]
struct DraftFile {
    version: u32,
    drafts: Vec<Draft>,
}

pub(super) struct Store {
    directory: PathBuf,
    _lock: File,
}

impl Store {
    pub fn open(directory: PathBuf) -> Result<(Self, Vec<Draft>)> {
        fs::create_dir_all(&directory)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(directory.join("drafts.lock"))?;
        lock.try_lock().context("Drafts are in use by another RaptorLLM window.")?;
        let drafts = match File::open(directory.join("drafts.json")) {
            Ok(file) => {
                let data: DraftFile =
                    serde_json::from_reader(file).context("Cannot read drafts.json. The existing file was left unchanged.")?;
                ensure!(
                    data.version == 1,
                    "Unsupported draft version. The existing file was left unchanged."
                );
                data.drafts
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e.into()),
        };
        Ok((Self { directory, _lock: lock }, drafts))
    }

    pub fn save(&self, drafts: Vec<Draft>) -> Result<()> {
        let mut file = tempfile::NamedTempFile::new_in(&self.directory)?;
        serde_json::to_writer(&mut file, &DraftFile { version: 1, drafts })?;
        file.as_file().sync_all()?;
        file.persist(self.directory.join("drafts.json"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persists_replacements_and_empty_state() {
        let dir = tempfile::tempdir().unwrap();
        let (store, _) = Store::open(dir.path().into()).unwrap();
        let draft = Draft {
            id: "a".into(),
            model: "m".into(),
            input: "unsent".into(),
            system: "s".into(),
        };
        store.save(vec![draft.clone()]).unwrap();
        assert!(Store::open(dir.path().into()).is_err());
        drop(store);
        let (store, restored) = Store::open(dir.path().into()).unwrap();
        assert_eq!(restored, vec![draft]);
        store.save(vec![]).unwrap();
        drop(store);
        assert!(Store::open(dir.path().into()).unwrap().1.is_empty());
    }

    #[test]
    fn malformed_or_future_files_are_left_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("drafts.json");
        for contents in ["broken", r#"{"version":2,"drafts":[]}"#] {
            fs::write(&path, contents).unwrap();
            assert!(Store::open(dir.path().into()).is_err());
            assert_eq!(fs::read_to_string(&path).unwrap(), contents);
        }
    }
}
