use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u8)]
pub enum LoadChoice {
    Replace = 1,
    Together = 2,
}

#[derive(Debug)]
pub struct LoadConflict {
    pub residents: Vec<String>,
    pub required: Option<u64>,
    pub available: Option<u64>,
}

impl LoadConflict {
    pub fn can_share(&self) -> bool {
        self.required.zip(self.available).is_some_and(|(need, free)| need <= free)
    }
}

// The live reading already excludes resident allocations. The second limit
// reserves the residents' full contexts even when their caches grow lazily.
#[cfg(not(feature = "blood"))]
fn share_budget(total: u64, free: u64, used: u64) -> u64 {
    free.saturating_sub(512 << 20)
        .min(total.saturating_sub(900 << 20).saturating_sub(used))
}

#[cfg(feature = "blood")]
fn share_budget(total: u64, free: u64, used: u64) -> u64 {
    unsafe extern "C" {
        fn raptor_share_budget(total: u64, free: u64, used: u64) -> u64;
    }
    raptor_blood::checked(unsafe { raptor_share_budget(total, free, used) })
}

#[derive(Debug, PartialEq)]
enum Action {
    Select,
    Load,
    Reuse,
    Replace,
    Measure,
    Share,
    Confirm,
}

struct SwitchRequest {
    select_only: bool,
    occupied: bool,
    present: bool,
    current: bool,
    choice: Option<LoadChoice>,
    confirmed_set: bool,
}

impl SwitchRequest {
    #[cfg(feature = "blood")]
    fn next(&self, fit: Option<bool>) -> Action {
        #[repr(C)]
        struct SwitchFacts {
            select_only: bool,
            occupied: bool,
            present: bool,
            current: bool,
            confirmed_set: bool,
        }
        unsafe extern "C" {
            fn raptor_model_switch(facts: *const SwitchFacts, choice: u8, fit: u8) -> u8;
        }
        let facts = SwitchFacts {
            select_only: self.select_only,
            occupied: self.occupied,
            present: self.present,
            current: self.current,
            confirmed_set: self.confirmed_set,
        };
        let op = raptor_blood::checked(unsafe {
            raptor_model_switch(&facts, self.choice.map_or(0, |c| c as u8), fit.map_or(0, |fits| 1 + u8::from(fits)))
        });
        match op {
            0 => Action::Select,
            1 => Action::Load,
            2 => Action::Reuse,
            3 => Action::Replace,
            4 => Action::Measure,
            5 => Action::Share,
            6 => Action::Confirm,
            _ => panic!("Invalid model switch operation {op}"),
        }
    }

    #[cfg(not(feature = "blood"))]
    fn next(&self, fit: Option<bool>) -> Action {
        match (self.occupied, self.choice, fit) {
            (false, _, _) if self.select_only => Action::Select,
            (false, _, _) => Action::Load,
            _ if self.present && self.current => Action::Reuse,
            (_, Some(LoadChoice::Replace), _) if self.confirmed_set => Action::Replace,
            (_, _, None) => Action::Measure,
            (_, Some(LoadChoice::Together), Some(true)) if !self.present && self.confirmed_set => Action::Share,
            _ => Action::Confirm,
        }
    }
}

#[test]
fn sharing_requires_both_live_and_total_capacity() {
    let gib = 1u64 << 30;
    let mut conflict = LoadConflict {
        residents: vec!["first".into()],
        required: Some(4 * gib),
        available: Some(share_budget(12 * gib, 8 * gib, 6 * gib)),
    };
    assert!(conflict.can_share());
    conflict.available = Some(share_budget(12 * gib, 4 * gib, 6 * gib));
    assert!(!conflict.can_share());
    conflict.available = Some(share_budget(12 * gib, 8 * gib, 8 * gib));
    assert!(!conflict.can_share());
    conflict.available = None;
    assert!(!conflict.can_share());
    conflict.available = Some(4 * gib);
    assert!(conflict.can_share());
    conflict.required = None;
    assert!(!conflict.can_share());
}

impl AppState {
    pub(super) async fn residents(&self) -> Vec<String> {
        self.governor
            .lock()
            .await
            .snapshot()
            .into_iter()
            .filter(|m| matches!(m.state, ModelResidencyState::ActiveGpu | ModelResidencyState::CoResident))
            .map(|m| m.id)
            .collect()
    }

    pub(crate) async fn resident(&self, id: &str) -> bool {
        matches!(
            self.governor.lock().await.state_of(id),
            ModelResidencyState::ActiveGpu | ModelResidencyState::CoResident
        )
    }

    /// Check the live set under the load lock, including on confirmation. A stale
    /// dialog must not grant permission to evict a different model.
    pub async fn prepare_desktop_model(
        self: &Arc<Self>,
        id: &str,
        select_only: bool,
        decision: Option<(LoadChoice, Vec<String>)>,
    ) -> Result<Option<LoadConflict>, String> {
        let _guard = self.load_lock.lock().await;
        let entry = self
            .catalog()
            .iter()
            .find(|m| m.id == id && !m.is_mmproj)
            .cloned()
            .filter(|e| self.current_entry(e))
            .ok_or("Model changed. Rescan the library and retry.")?;
        if self.engine_kind(&entry) == "unsupported" {
            return Err(format!("Unsupported model architecture: {}", entry.arch));
        }
        let residents = self.residents().await;
        let present = residents.contains(&entry.id);
        let request = SwitchRequest {
            select_only,
            occupied: !residents.is_empty(),
            present,
            current: present
                && !entry.revision.is_empty()
                && ((self.active_meta.read().unwrap().as_ref().is_some_and(|m| m.0 == entry.id)
                    && self.active_revision.read().unwrap().0 == entry.revision)
                    || self
                        .parked
                        .lock()
                        .unwrap()
                        .get(id)
                        .is_some_and(|m| m.engine.model_revision() == entry.revision)),
            choice: decision.as_ref().map(|d| d.0),
            confirmed_set: decision.as_ref().is_some_and(|d| d.1 == residents),
        };
        let together = match request.next(None) {
            Action::Select => return Ok(None),
            Action::Load => false,
            Action::Reuse => {
                self.governor.lock().await.touch(id, Instant::now());
                return Ok(None);
            }
            Action::Replace => {
                if self.native.try_lock().is_err() {
                    return Err("A model is busy. Wait for the current request to finish before switching.".into());
                }
                for old in &residents {
                    self.sleep_model_locked(old).await;
                }
                false
            }
            Action::Measure => {
                let state = self.clone();
                let target = entry.clone();
                let cpu_only = self.cpu_only_models().await;
                let mut conflict = tokio::task::spawn_blocking(move || state.conflict(&target, residents, &cpu_only))
                    .await
                    .map_err(|e| e.to_string())?;
                if present {
                    conflict.required = None;
                }
                if request.next(Some(conflict.can_share())) != Action::Share {
                    return Ok(Some(conflict));
                }
                true
            }
            _ => return Err("Missing model admission measurement.".into()),
        };
        if is_speech_arch(&entry.arch) {
            self.ensure_asr_locked(&entry, None).await?;
        } else {
            self.ensure_native_locked(&entry, together).await?;
        }
        Ok(None)
    }

    fn conflict(&self, target: &CatalogEntry, residents: Vec<String>, cpu_only: &[String]) -> LoadConflict {
        let catalog = self.catalog();
        let required = self.full_gpu_bytes(target, &catalog);
        let bridge = !is_speech_arch(&target.arch) && self.engine_kind(target) != "native-vulkan";
        let unknown = self.capacity_unknown()
            && gpu_candidate(self.cfg.backend, bridge)
            && residents.iter().any(|id| id != &target.id && !cpu_only.contains(id));
        let available = (!unknown).then(raptor_engine::fit::live_vram).flatten().and_then(|(total, free)| {
            let used = residents.iter().try_fold(0u64, |sum, id| {
                let model = catalog.iter().find(|m| &m.id == id)?;
                sum.checked_add(self.full_gpu_bytes(model, &catalog)?)
            })?;
            Some(share_budget(total, free, used))
        });
        LoadConflict {
            residents,
            required,
            available,
        }
    }

    fn full_gpu_bytes(&self, entry: &CatalogEntry, catalog: &[CatalogEntry]) -> Option<u64> {
        if self.engine_kind(entry) != "native-vulkan" || entry.is_speech() || self.cfg.backend != raptor_engine::BackendKind::Vulkan {
            return None;
        }
        let file = raptor_gguf::GgufFile::open(&entry.path).ok()?;
        let bytes = raptor_engine::fit::resident_bytes(&file, self.engine_options(entry))?;
        if ["RAPTOR_DFLASH_MODEL", "RAPTOR_MTP_FROM"]
            .iter()
            .any(|key| std::env::var_os(key).is_some())
        {
            return None;
        }
        let (draft, draft_path) = match self.draft_choice(entry) {
            raptor_engine::DraftChoice::Model { path, .. } => (std::fs::metadata(&path).ok()?.len(), Some(path)),
            raptor_engine::DraftChoice::FromEnv if std::env::var_os("RAPTOR_DRAFT_MODEL").is_some() => return None,
            _ => (0, None),
        };
        let bytes = bytes.checked_add(draft)?.checked_add(512 << 20)?;
        component_bytes(bytes, draft_path.as_deref(), &self.companions(entry, catalog))
    }
}

fn component_bytes(bytes: u64, draft: Option<&std::path::Path>, companions: &[&CatalogEntry]) -> Option<u64> {
    let canonical_draft = draft.and_then(|path| std::fs::canonicalize(path).ok());
    companions.iter().try_fold(bytes, |total, file| {
        let same = draft.is_some_and(|path| path == file.path)
            || canonical_draft
                .as_ref()
                .is_some_and(|path| std::fs::canonicalize(&file.path).ok().as_ref() == Some(path));
        if same {
            Some(total)
        } else {
            total.checked_add(file.size_bytes)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_dialog_never_authorizes_eviction_or_sharing() {
        let mut request = SwitchRequest {
            select_only: false,
            occupied: true,
            present: false,
            current: false,
            choice: Some(LoadChoice::Replace),
            confirmed_set: false,
        };
        assert_eq!(request.next(None), Action::Measure);
        assert_eq!(request.next(Some(true)), Action::Confirm);
        request.confirmed_set = true;
        assert_eq!(request.next(None), Action::Replace);
        request.choice = Some(LoadChoice::Together);
        assert_eq!(request.next(None), Action::Measure);
        assert_eq!(request.next(Some(true)), Action::Share);
        assert_eq!(request.next(Some(false)), Action::Confirm);
        request.present = true;
        assert_eq!(request.next(Some(true)), Action::Confirm);
        request.current = true;
        assert_eq!(request.next(None), Action::Reuse);
    }

    #[tokio::test]
    async fn resident_revision_requires_a_fresh_choice_and_refuses_busy_replacement() {
        use std::io::Write;
        let root = tempfile::tempdir().unwrap();
        crate::tests::tiny_gguf(&root.path().join("model.gguf"));
        let st = AppState::new(ServerConfig {
            models_dirs: vec![root.path().to_path_buf()],
            history_dir: None,
            ..Default::default()
        });
        let entry = st.catalog().iter().find(|entry| entry.id == "model").unwrap().clone();
        st.governor
            .lock()
            .await
            .set_state(&entry.id, 1024, ModelResidencyState::ActiveGpu, Instant::now());
        *st.active_meta.write().unwrap() = Some((entry.id.clone(), raptor_tok::TemplateFamily::Raw, false, false));
        st.active_revision.write().unwrap().0 = entry.revision.clone();
        assert!(st.prepare_desktop_model(&entry.id, true, None).await.unwrap().is_none());

        std::fs::OpenOptions::new()
            .append(true)
            .open(&entry.path)
            .unwrap()
            .write_all(&[0])
            .unwrap();
        st.rescan();
        let changed = st.catalog().iter().find(|model| model.id == entry.id).unwrap().clone();
        assert_ne!(entry.revision, changed.revision);
        let conflict = st.prepare_desktop_model(&entry.id, true, None).await.unwrap().unwrap();
        assert_eq!(conflict.residents, vec![entry.id.clone()]);
        assert!(!conflict.can_share());
        st.active_revision.write().unwrap().0.clear();
        assert!(st.prepare_desktop_model(&entry.id, true, None).await.unwrap().is_some());
        let busy = st.native.lock().await;
        let result = st
            .prepare_desktop_model(&entry.id, true, Some((LoadChoice::Replace, vec![entry.id.clone()])))
            .await;
        assert!(result.unwrap_err().contains("busy"));
        assert!(st.resident(&entry.id).await);
        drop(busy);
    }

    #[test]
    fn matching_draft_component_is_counted_once() {
        let make = |path: &str, size_bytes| CatalogEntry {
            id: path.into(),
            revision: String::new(),
            path: path.into(),
            size_bytes,
            arch: "dflash".into(),
            quant_summary: String::new(),
            n_layers: 0,
            n_ctx_train: 0,
            embedding_length: None,
            embedded_mtp: false,
            sha256: None,
            is_mmproj: true,
        };
        let draft = make("draft.gguf", 40);
        let other = make("other.gguf", 50);
        assert_eq!(component_bytes(140, Some(&draft.path), &[&draft, &other]), Some(190));
        assert_eq!(component_bytes(140, None, &[&draft, &other]), Some(230));
        assert_eq!(component_bytes(u64::MAX, None, &[&draft]), None);
    }
}
