use super::*;
use std::collections::HashMap;

#[derive(Default)]
pub struct Library {
    pub results: Value,
    pub files: Value,
    pub drive: Value,
    pub issues: Value,
    query: String,
    category: usize,
    repo: String,
    file_pick: Option<String>,
    confirmation: String,
    drive_change: Option<DriveChange>,
    drive_pack: String,
    pub checked_packs: bool,
    context: HashMap<String, usize>,
    examples: String,
}

enum DriveChange {
    Build,
    Automatic,
    Off,
    Pack(String),
}

impl DriveChange {
    fn action(&self) -> &str {
        match self {
            Self::Build => "build",
            Self::Automatic => "auto",
            Self::Off => "off",
            Self::Pack(_) => "download",
        }
    }

    fn label(&self) -> &str {
        match self {
            Self::Build => "Build Drive pack",
            Self::Automatic => "Use automatic mode",
            Self::Off => "Turn off Raptor Drive",
            Self::Pack(_) => "Download Drive pack",
        }
    }
}

fn catalog() -> &'static Value {
    static DATA: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    DATA.get_or_init(|| serde_json::from_str(include_str!("catalog.json")).expect("packaged catalog"))
}
fn repo_id(input: &str) -> Option<String> {
    let input = input.trim().strip_prefix("https://huggingface.co/").unwrap_or(input.trim());
    let mut parts = input.split('/');
    let (owner, repo) = (parts.next()?, parts.next()?);
    let valid = |s: &str| !s.is_empty() && !s.starts_with('.') && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
    (valid(owner) && valid(repo)).then(|| format!("{owner}/{repo}"))
}

fn ready_models<'a>(job: &Value, models: &'a [Value]) -> Vec<&'a str> {
    let Some(root) = job["models_dir"].as_str().filter(|path| !path.is_empty()) else {
        return vec![];
    };
    if job["state"] != "done" {
        return vec![];
    }
    let folder = std::path::Path::new(root).join(txt(&job["repo"]).replace('/', "_"));
    let files = list(&job["files"]);
    models
        .iter()
        .filter_map(|model| {
            let id = model["id"].as_str()?;
            let path = std::path::Path::new(model["path"].as_str()?);
            if model["is_mmproj"] == true
                || !list(&model["modalities"]).iter().any(|mode| mode == "text")
                || !files
                    .iter()
                    .any(|file| file["model"] == id && folder.join(txt(&file["name"])) == path)
            {
                return None;
            }
            (models.iter().filter(|entry| txt(&entry["id"]).eq_ignore_ascii_case(id)).count() == 1).then_some(id)
        })
        .collect()
}

impl Desktop {
    pub fn pick_folder(&mut self, destination: bool) {
        if let Some(path) = rfd::FileDialog::new().pick_folder() {
            self.post(
                if destination { Job::Destination } else { Job::Update },
                if destination { "folders" } else { "folders/library" },
                json!({"path":path}),
            );
            if !matches!(self.page, Page::Hub | Page::Downloads) {
                self.page = Page::Library;
            }
        }
    }
    pub fn models(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            if ui.button("+  Add folder").clicked() {
                self.pick_folder(false);
            }
            if ui.button("Rescan").clicked() {
                self.post(Job::Update, "folders/library", json!({}));
            }
            if ui.button("Change download folder").clicked() {
                self.pick_folder(true);
            }
        });
        ui.weak(format!("Downloads   {}", txt(&self.queue["models_dir"])));
        for dir in list(&self.queue["library"]).to_vec() {
            ui.horizontal_wrapped(|ui| {
                if ui.small_button("Stop indexing").clicked() {
                    self.post(Job::Update, "folders/library", json!({"path":dir,"remove":true}));
                }
                ui.label(txt(&dir));
            });
        }
        if !list(&self.library.issues["issues"]).is_empty() {
            ui.collapsing("Skipped files", |ui| ui.label(self.library.issues["issues"].to_string()));
        }
        ui.add_space(10.);
        let models = list(&self.status["models"]).to_vec();
        if models.is_empty() {
            ui.label("No models found. Add a folder with GGUF files or choose one in Model Hub.");
            if ui.add(super::ui::primary("Browse Model Hub")).clicked() {
                self.page = Page::Hub;
            }
        }
        for m in models {
            let id = txt(&m["id"]);
            let active = self.status["active"]["id"] == id;
            ui.push_id(id, |ui| {
                super::ui::card(ui, |ui| {
                    ui.label(RichText::new(id).size(17.).strong());
                    ui.weak(format!(
                        "{}   ·   {}   ·   {}   ·   {}   ·   {}",
                        txt(&m["arch"]),
                        txt(&m["quant"]),
                        size(&m["size_bytes"]),
                        txt(&m["engine"]),
                        match txt(&m["residency"]) {
                            "active_gpu" => "Loaded",
                            "warm_sleep" => "Unloaded",
                            "cold_catalog" => "On disk",
                            other => other,
                        }
                    ));
                    ui.horizontal_wrapped(|ui| {
                        if !m["is_mmproj"].as_bool().unwrap_or(false) {
                            let text = list(&m["modalities"]).iter().any(|v| v == "text");
                            if text && ui.add(super::ui::primary("Chat with this model")).clicked() {
                                self.selected = id.to_owned();
                                self.page = Page::Chat;
                            }
                            let op = if active { "sleep" } else { "load" };
                            if ui
                                .add_enabled(!self.busy(Job::Update), egui::Button::new(if active { "Unload" } else { "Load" }))
                                .clicked()
                            {
                                self.post(Job::Update, &format!("models/{}/{op}", escape(id)), json!({}));
                            }
                            if text && m["engine"] == "native-vulkan" && self.status["drive_available"] == true {
                                let open = self.library.drive["model"] == id;
                                if ui.button(if open { "Hide Raptor Drive" } else { "Raptor Drive" }).clicked() {
                                    self.library.drive = Value::Null;
                                    self.library.drive_change = None;
                                    self.library.drive_pack.clear();
                                    self.library.examples.clear();
                                    if !open {
                                        self.post(Job::Drive, "drive", json!({"model":id,"action":"inspect"}));
                                    }
                                }
                            }
                        }
                        if ui.button("Delete…").clicked() {
                            self.library.confirmation = format!("delete-{id}-{}", m["revision"]);
                        }
                    });
                    if self.library.confirmation == format!("delete-{id}-{}", m["revision"]) {
                        ui.colored_label(
                            Color32::LIGHT_RED,
                            format!("Permanently delete all {} part(s) of {}?", m["parts"], txt(&m["path"])),
                        );
                        if ui.button("Delete files permanently").clicked() {
                            self.request(
                                Job::Update,
                                "DELETE",
                                format!("ocak/models/{}", escape(id)),
                                Value::Null,
                                Some(txt(&m["revision"]).into()),
                            );
                            self.library.confirmation.clear();
                        }
                        if ui.button("Cancel").clicked() {
                            self.library.confirmation.clear();
                        }
                    }
                    if m["engine"] == "native-vulkan" {
                        ui.collapsing("Context window", |ui| {
                            let n = self
                                .library
                                .context
                                .entry(id.into())
                                .or_insert(m["context_override"].as_u64().unwrap_or(0) as usize);
                            ui.add(egui::DragValue::new(n).range(0..=262144).speed(128));
                            let n = *n;
                            ui.weak(format!("0 uses the default. Current request is {} tokens.", m["requested_context"]));
                            if ui.button("Apply context and unload").clicked() {
                                self.post(Job::Update, "context", json!({"model":id,"context":n}));
                            }
                        });
                    }
                    if self.library.drive["model"] == id {
                        self.drive(ui, id);
                    }
                })
            });
        }
    }
    fn drive(&mut self, ui: &mut Ui, id: &str) {
        let d = self.library.drive.clone();
        let active = self.status["active"]["id"] == id;
        let source = txt(&d["source"]);
        let mode = match source {
            "automatic" => "Automatic",
            "local" => "Local pack",
            "github" => "Published pack",
            "off" => "Off",
            "invalid" => "Saved pack is incompatible",
            _ => "Unknown",
        };
        ui.separator();
        ui.heading("Raptor Drive");
        ui.label(format!("Current mode: {mode}"));
        ui.weak(format!(
            "Compatible · {} · Drive v{}",
            txt(&d["family"]),
            txt(&self.status["drive_version"])
        ));
        if let Some(pack) = d["pack_version"].as_str() {
            ui.weak(format!("Installed pack v{pack}"));
        }
        ui.weak(if active {
            "Applying a change unloads this model. It reloads the next time you use it."
        } else {
            "Changes apply the next time this model loads."
        });
        ui.horizontal_wrapped(|ui| {
            if source != "automatic" && ui.add(super::ui::primary("Use automatic mode")).clicked() {
                self.library.drive_change = Some(DriveChange::Automatic);
            }
            if source != "off" && ui.button("Turn off Raptor Drive").clicked() {
                self.library.drive_change = Some(DriveChange::Off);
            }
        });
        ui.collapsing("Build a local Drive pack", |ui| {
            ui.label("Use the built-in coding examples or add your own. Examples stay on this computer.");
            ui.add(
                egui::TextEdit::multiline(&mut self.library.examples)
                    .desired_rows(3)
                    .desired_width(f32::INFINITY)
                    .hint_text("Optional code examples, one per line"),
            );
            if ui.button("Build Drive pack").clicked() {
                self.library.drive_change = Some(DriveChange::Build);
            }
        });
        if ui.button("Check for compatible packs").clicked() {
            self.post(Job::DriveCheck, "drive", json!({"model":id,"action":"check"}));
        }
        let offers = list(&d["offers"]);
        if let Some(first) = offers.first() {
            if !offers.iter().any(|pack| pack["sha256"] == self.library.drive_pack) {
                self.library.drive_pack = txt(&first["sha256"]).to_owned();
            }
            let pack_label = |pack: &Value| {
                let installed = pack["sha256"] == d["installed_sha256"];
                format!("v{}{}", txt(&pack["version"]), if installed { " · installed" } else { "" })
            };
            let selected = offers
                .iter()
                .find(|pack| pack["sha256"] == self.library.drive_pack)
                .unwrap_or(first);
            egui::ComboBox::from_id_salt("drive-versions")
                .selected_text(pack_label(selected))
                .show_ui(ui, |ui| {
                    for pack in offers {
                        ui.selectable_value(&mut self.library.drive_pack, txt(&pack["sha256"]).to_owned(), pack_label(pack));
                    }
                });
            let pack = offers
                .iter()
                .find(|pack| pack["sha256"] == self.library.drive_pack)
                .unwrap_or(first);
            ui.weak(format!("{} · Tested on {}", size(&pack["size"]), txt(&pack["gpu"])));
            if ui
                .add_enabled(pack["sha256"] != d["installed_sha256"], super::ui::primary("Download Drive pack"))
                .clicked()
            {
                self.library.drive_change = Some(DriveChange::Pack(self.library.drive_pack.clone()));
            }
        } else if self.library.checked_packs {
            ui.label("No published Drive packs match this model.");
        }
        if let Some(change) = self.library.drive_change.as_ref() {
            ui.separator();
            ui.label(format!("{} for {id}?", change.label()));
            if active {
                ui.colored_label(Color32::LIGHT_YELLOW, "This will unload the active model.");
            }
            if matches!(source, "local" | "github") {
                ui.label("This replaces the saved Drive pack.");
            }
            let label = change.label().to_owned();
            ui.horizontal_wrapped(|ui| {
                if ui.add(super::ui::primary(label)).clicked() {
                    let change = self.library.drive_change.take().expect("visible confirmation");
                    let mut body = json!({"model":id,"action":change.action()});
                    match change {
                        DriveChange::Pack(digest) => body["sha256"] = json!(digest),
                        DriveChange::Build => body["examples"] = json!(self.library.examples),
                        _ => {}
                    }
                    self.post(Job::Drive, "drive", body);
                }
                if ui.button("Cancel").clicked() {
                    self.library.drive_change = None;
                }
            });
        }
    }
    fn open_repo(&mut self, id: &str) {
        self.library.repo = id.to_owned();
        self.library.files = Value::Null;
        self.library.file_pick = None;
        self.get(Job::Files, &format!("hf/files?repo={}", escape(id)));
    }
    pub fn refresh_reviewed_files(&mut self) {
        if !self.library.files.is_null() {
            let repo = self.library.repo.clone();
            self.open_repo(&repo);
        }
    }
    pub fn hub(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            let response = ui.add(
                egui::TextEdit::singleline(&mut self.library.query)
                    .hint_text("Filter picks, search Hugging Face, or paste owner/repository")
                    .desired_width(400.),
            );
            if response.changed() {
                self.library.results = Value::Null;
                self.library.files = Value::Null;
            }
            if ui.button("Search online").clicked() || (response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))) {
                if let Some(repo) = repo_id(&self.library.query) {
                    self.open_repo(&repo);
                } else {
                    self.get(
                        Job::Search,
                        &format!("hf/search?sort=trendingScore&q={}", escape(self.library.query.trim())),
                    );
                }
            }
        });
        if self.busy(Job::Files) {
            ui.label("Looking up GGUF files…");
            return;
        }
        if !self.library.files.is_null() {
            if ui.button("Back to results").clicked() {
                self.library.files = Value::Null;
                return;
            }
            ui.heading(&self.library.repo);
            self.download_folder(ui);
            self.review_files(ui);
            return;
        }
        let cats = ["Top 10", "General", "Coding", "Reasoning", "Vision"];
        ui.horizontal_wrapped(|ui| {
            for (i, name) in cats.iter().enumerate() {
                if ui.selectable_value(&mut self.library.category, i, *name).clicked() {
                    self.library.results = Value::Null;
                }
            }
        });
        if !self.library.results.is_null() {
            let results = list(&self.library.results["models"]).to_vec();
            ui.label(format!("{} Hugging Face results", results.len()));
            for repo in results {
                let id = txt(&repo["id"]);
                if ui.button(id).clicked() {
                    self.open_repo(id);
                }
            }
            return;
        }
        let cat = cats[self.library.category];
        let query = self.library.query.trim().to_lowercase();
        let models = list(&catalog()["models"]);
        let picks: Vec<_> = if query.is_empty() {
            list(&catalog()["picks"][cat])
                .iter()
                .filter_map(|repo| models.iter().find(|m| m["repo"] == *repo))
                .collect()
        } else {
            models.iter().filter(|m| m.to_string().to_lowercase().contains(&query)).collect()
        };
        if picks.is_empty() {
            ui.label("No curated models match. Try another filter or search Hugging Face.");
        }
        for model in picks {
            super::ui::card(ui, |ui| {
                ui.label(RichText::new(txt(&model["name"])).strong().size(18.));
                ui.label(txt(&model["description"]));
                ui.weak(format!(
                    "{}   ·   {}   ·   {}",
                    txt(&model["repo"]),
                    txt(&model["quant"]),
                    size(&model["size"])
                ));
                if ui.button("Review files").clicked() {
                    self.open_repo(txt(&model["repo"]));
                }
            });
        }
    }

    fn download_folder(&mut self, ui: &mut Ui) {
        let destination = txt(&self.queue["models_dir"]);
        ui.label(if destination.is_empty() {
            "Looking up the download folder…".into()
        } else {
            format!("Save to {destination}")
        });
        if ui
            .add_enabled(
                !self.busy(Job::Destination) && !self.busy(Job::Enqueue) && self.queue["can_change_folder"] == true,
                egui::Button::new("Change download folder"),
            )
            .clicked()
        {
            self.pick_folder(true);
        }
    }

    fn review_files(&mut self, ui: &mut Ui) {
        let files = list(&self.library.files["files"]);
        if files.is_empty() {
            ui.label("This repository has no GGUF files available for download.");
            return;
        }
        ui.add_space(8.);
        ui.heading("Choose a file");
        ui.weak("Split models include every shard. A matching projector can be downloaded for image input.");
        let pending = self.busy(Job::Enqueue) || self.busy(Job::Destination);
        let mut selection = self.library.file_pick.clone();
        let in_queue = |path: &str| {
            list(&self.queue["downloads"]).iter().any(|job| {
                job["repo"] == self.library.repo
                    && job["models_dir"] == self.queue["models_dir"]
                    && matches!(txt(&job["state"]), "running" | "queued" | "verifying")
                    && list(&job["files"]).iter().any(|part| part["path"] == path)
            })
        };
        for file in files {
            let Some(path) = file["path"].as_str() else { continue };
            let state = if file["downloaded"] == true {
                " · On disk"
            } else if in_queue(path) {
                " · In queue"
            } else {
                ""
            };
            let selectable = !pending && state.is_empty();
            let selected = selection.as_deref() == Some(path) && (selectable || pending);
            let label = format!("{}   ·   {}{state}", txt(&file["name"]), size(&file["size"]));
            if ui.add_enabled(selectable, egui::Button::selectable(selected, label)).clicked() {
                selection = Some(path.to_owned());
            }
        }
        ui.add_space(8.);
        if let Some(file) = selection.as_ref().and_then(|path| files.iter().find(|f| f["path"] == *path)) {
            let path = txt(&file["path"]);
            let label = if pending {
                "Preparing download…".to_owned()
            } else if file["kind"] == "mmproj" {
                format!("Download projector · {}", size(&file["size"]))
            } else {
                format!("Download model · {}", size(&file["size"]))
            };
            if ui
                .add_enabled(
                    !pending && file["downloaded"] != true && !in_queue(path) && self.queue["models_dir"].is_string(),
                    super::ui::primary(label),
                )
                .clicked()
            {
                self.post(
                    Job::Enqueue,
                    "hf/download",
                    json!({"repo":self.library.repo,"files":[path],"expected_dir":self.queue["models_dir"]}),
                );
            }
        }
        self.library.file_pick = selection;
    }

    pub fn downloads(&mut self, ui: &mut Ui) {
        let jobs = list(&self.queue["downloads"]).to_vec();
        if jobs.is_empty() {
            ui.label("No downloads yet. Choose a model file in Model Hub.");
            if ui.add(super::ui::primary("Browse Model Hub")).clicked() {
                self.page = Page::Hub;
            }
        } else if jobs
            .iter()
            .any(|job| !matches!(txt(&job["state"]), "running" | "queued" | "verifying"))
            && ui.button("Clear finished downloads").clicked()
        {
            self.post(Job::Update, "hf/downloads/clear", json!({}));
        }
        for job in jobs {
            super::ui::card(ui, |ui| {
                let state = txt(&job["state"]);
                let (label, op, action) = match state {
                    "queued" => ("Queued", "cancel", "Cancel download"),
                    "running" => ("Downloading", "cancel", "Cancel download"),
                    "verifying" => ("Verifying files", "cancel", "Cancel download"),
                    "done" => ("Download complete", "", ""),
                    "failed" => ("Download failed", "resume", "Retry download"),
                    "cancelled" => ("Cancelled", "resume", "Resume download"),
                    "interrupted" => ("Interrupted", "resume", "Resume download"),
                    _ => ("Download unavailable", "", ""),
                };
                ui.heading(txt(&job["repo"]));
                ui.label(
                    RichText::new(label)
                        .strong()
                        .color(if state == "failed" { Color32::LIGHT_RED } else { MINT }),
                );
                ui.weak(format!("{} / {}", size(&job["done"]), size(&job["total"])));
                if let Some(total) = job["total"].as_f64().filter(|total| op == "cancel" && *total > 0.) {
                    let progress = (job["done"].as_f64().unwrap_or_default() / total).clamp(0., 1.);
                    ui.add(egui::ProgressBar::new(progress as f32).show_percentage());
                }
                if let Some(err) = job["error"].as_str() {
                    ui.colored_label(Color32::LIGHT_RED, err);
                }
                ui.collapsing("Files and destination", |ui| {
                    for file in list(&job["files"]) {
                        ui.label(txt(&file["name"]));
                    }
                    ui.weak(txt(&job["models_dir"]));
                });
                if !op.is_empty() && ui.add_enabled(!self.busy(Job::Update), egui::Button::new(action)).clicked() {
                    self.post(Job::Update, &format!("hf/downloads/{}/{op}", job["id"]), json!({}));
                }
                if state == "done" {
                    let ready: Vec<_> = ready_models(&job, list(&self.status["models"]))
                        .into_iter()
                        .map(str::to_owned)
                        .collect();
                    if ready.is_empty() && ui.button("Open My models").clicked() {
                        self.page = Page::Library;
                        self.get(Job::Issues, "folders/library");
                    }
                    for id in &ready {
                        let label = if ready.len() == 1 {
                            "Chat with this model".to_owned()
                        } else {
                            format!("Chat with {id}")
                        };
                        if ui.add(super::ui::primary(label)).clicked() {
                            self.selected.clone_from(id);
                            self.page = Page::Chat;
                        }
                    }
                }
            });
        }
        ui.add_space(8.);
        self.download_folder(ui);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catalog_integrity() {
        for picks in catalog()["picks"].as_object().unwrap().values() {
            assert_eq!(list(picks).len(), 10);
            for id in list(picks) {
                assert!(list(&catalog()["models"]).iter().any(|m| m["repo"] == *id));
            }
        }
        assert_eq!(
            repo_id("https://huggingface.co/owner/model/tree/main").as_deref(),
            Some("owner/model")
        );
        assert!(repo_id("https://example.org/owner/model").is_none());
    }

    #[test]
    fn chat_handoff_requires_the_verified_catalog_file() {
        let job = json!({
            "state": "done", "repo": "author/model", "models_dir": "downloads",
            "files": [
                {"model": "model", "name":"model-00001-of-00002.gguf"},
                {"model": "model", "name":"model-00002-of-00002.gguf"},
                {"model": "mmproj", "name":"mmproj.gguf"}
            ]
        });
        let model = json!({
            "id":"model", "path":"downloads/author_model/model-00001-of-00002.gguf", "modalities":["text"]
        });
        let companion = json!({
            "id":"mmproj", "path":"downloads/author_model/mmproj.gguf", "modalities":["text"], "is_mmproj":true
        });
        let other_copy = json!({
            "id":"model", "path":"other/model-00001-of-00002.gguf", "modalities":["text"]
        });
        assert_eq!(ready_models(&job, &[model.clone(), companion]), ["model"]);
        assert!(ready_models(&job, std::slice::from_ref(&other_copy)).is_empty());
        assert!(ready_models(&job, &[other_copy, model.clone()]).is_empty());
        let mut verifying = job;
        verifying["state"] = json!("verifying");
        assert!(ready_models(&verifying, &[model]).is_empty());
    }
}
