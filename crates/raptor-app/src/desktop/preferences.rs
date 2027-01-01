use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs::{self, File},
    path::PathBuf,
};

use super::chat::Generation;

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Preset {
    pub system: String,
    pub generation: Generation,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Preferences {
    pub version: u32,
    #[serde(alias = "credits_seen")]
    pub welcome_seen: bool,
    pub sidebar: bool,
    pub page: String,
    pub zoom: f32,
    pub high_contrast: bool,
    pub window_size: Option<[f32; 2]>,
    pub generation: HashMap<String, Generation>,
    pub presets: HashMap<String, Preset>,
    pub compare_pins: Vec<String>,
    pub recent_files: Vec<PathBuf>,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            version: 1,
            welcome_seen: false,
            sidebar: true,
            page: "Chat".into(),
            zoom: 1.0,
            high_contrast: false,
            window_size: None,
            generation: HashMap::new(),
            presets: HashMap::new(),
            compare_pins: Vec::new(),
            recent_files: Vec::new(),
        }
    }
}

impl Preferences {
    pub fn update_chat(&mut self, chat: Option<&super::chat::Chat>) {
        if let Some(chat) = chat {
            self.generation = chat.generation.clone();
            self.recent_files = chat.recent_files.clone();
        }
    }
}

pub(super) struct Store {
    directory: PathBuf,
    _lock: File,
}

impl Store {
    pub fn open(directory: PathBuf) -> Result<(Self, Preferences)> {
        fs::create_dir_all(&directory)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(directory.join("preferences.lock"))?;
        lock.try_lock().context("Preferences are in use by another RaptorLLM window.")?;
        let preferences = match File::open(directory.join("preferences.json")) {
            Ok(file) => {
                let prefs: Preferences =
                    serde_json::from_reader(file).context("Cannot read preferences.json. The existing file was left unchanged.")?;
                ensure!(
                    prefs.version == 1,
                    "Unsupported preferences version. The existing file was left unchanged."
                );
                ensure!(prefs.zoom.is_finite() && (0.7..=2.0).contains(&prefs.zoom), "Invalid saved zoom.");
                prefs
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Preferences::default(),
            Err(e) => return Err(e.into()),
        };
        Ok((Self { directory, _lock: lock }, preferences))
    }

    pub fn save(&self, preferences: &Preferences) -> Result<()> {
        let mut file = tempfile::NamedTempFile::new_in(&self.directory)?;
        serde_json::to_writer(&mut file, preferences)?;
        file.as_file().sync_all()?;
        file.persist(self.directory.join("preferences.json"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preferences_round_trip_and_lock() {
        let dir = tempfile::tempdir().unwrap();
        let (store, mut prefs) = Store::open(dir.path().into()).unwrap();
        assert!(!prefs.welcome_seen);
        assert!(Store::open(dir.path().into()).is_err());
        prefs.welcome_seen = true;
        prefs.sidebar = false;
        prefs.compare_pins = vec!["run-1".into(), "run-2".into()];
        prefs.presets.insert(
            "concise".into(),
            Preset {
                system: "Be concise".into(),
                generation: Generation::default(),
            },
        );
        store.save(&prefs).unwrap();
        drop(store);
        let (_, restored) = Store::open(dir.path().into()).unwrap();
        assert!(restored.welcome_seen);
        assert!(!restored.sidebar);
        assert_eq!(restored.compare_pins, vec!["run-1".to_owned(), "run-2".to_owned()]);
        assert_eq!(restored.presets["concise"].system, "Be concise");
    }

    #[test]
    fn damaged_and_future_preferences_are_not_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("preferences.json");
        for value in ["not json", r#"{"version":2}"#] {
            fs::write(&path, value).unwrap();
            assert!(Store::open(dir.path().into()).is_err());
            assert_eq!(fs::read_to_string(&path).unwrap(), value);
        }
    }

    #[test]
    fn isolated_run_does_not_replace_active_chat_preferences() {
        let mut prefs = Preferences::default();
        prefs.recent_files.push(PathBuf::from("existing.txt"));
        prefs.generation.insert("model".into(), Generation::default());
        prefs.update_chat(None);
        assert_eq!(prefs.recent_files, vec![PathBuf::from("existing.txt")]);
        assert!(prefs.generation.contains_key("model"));
    }
}
