use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoadChoice {
    Replace,
    Together,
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
fn share_budget(total: u64, free: u64, used: u64) -> u64 {
    free.saturating_sub(512 << 20)
        .min(total.saturating_sub(900 << 20).saturating_sub(used))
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
        let residents = self.residents().await;
        if residents.contains(&entry.id) {
            self.governor.lock().await.touch(id, Instant::now());
            return Ok(None);
        }
        if residents.is_empty() && select_only {
            return Ok(None);
        }
        let mut together = false;
        if !residents.is_empty() {
            let choice = decision.filter(|(_, expected)| expected == &residents).map(|(choice, _)| choice);
            if choice == Some(LoadChoice::Replace) {
                for old in &residents {
                    self.sleep_model_locked(old).await;
                }
            } else {
                let state = self.clone();
                let target = entry.clone();
                let conflict = tokio::task::spawn_blocking(move || state.conflict(&target, residents))
                    .await
                    .map_err(|e| e.to_string())?;
                if choice != Some(LoadChoice::Together) || !conflict.can_share() {
                    return Ok(Some(conflict));
                }
                together = true;
            }
        }
        if is_speech_arch(&entry.arch) {
            self.ensure_asr_locked(&entry, None).await?;
        } else if self.engine_kind(&entry) == "native-vulkan" {
            self.ensure_native_locked(&entry, together).await?;
        } else {
            self.ensure_bridge_locked(&entry).await?;
        }
        Ok(None)
    }

    fn conflict(&self, target: &CatalogEntry, residents: Vec<String>) -> LoadConflict {
        let catalog = self.catalog();
        let required = self.full_gpu_bytes(target, &catalog);
        let available = ocak_engine::fit::live_vram().and_then(|(total, free)| {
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
        if self.engine_kind(entry) != "native-vulkan" || entry.is_speech() || self.cfg.backend != ocak_engine::BackendKind::Vulkan {
            return None;
        }
        let file = ocak_gguf::GgufFile::open(&entry.path).ok()?;
        let bytes = ocak_engine::fit::resident_bytes(&file, self.engine_options(entry))?;
        if ["OCAK_DFLASH_MODEL", "OCAK_MTP_FROM"]
            .iter()
            .any(|key| std::env::var_os(key).is_some())
        {
            return None;
        }
        let draft = match self.draft_choice(entry) {
            ocak_engine::DraftChoice::Model { path, .. } => std::fs::metadata(path).ok()?.len(),
            ocak_engine::DraftChoice::FromEnv if std::env::var_os("OCAK_DRAFT_MODEL").is_some() => return None,
            _ => 0,
        };
        let bytes = bytes.checked_add(draft)?.checked_add(512 << 20)?;
        self.companions(entry, catalog)
            .iter()
            .try_fold(bytes, |total, f| total.checked_add(f.size_bytes))
    }
}
