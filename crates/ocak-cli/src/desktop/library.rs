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
    components: HashMap<String, bool>,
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

const CATEGORIES: [&str; 5] = ["Top 10", "General", "Coding", "Reasoning", "Vision"];

fn curated_models(category: &str, query: &str) -> Vec<&'static Value> {
    let models = list(&catalog()["models"]);
    if query.trim().is_empty() {
        return list(&catalog()["picks"][category])
            .iter()
            .filter_map(|repo| models.iter().find(|m| m["repo"] == *repo))
            .collect();
    }
    let query = query.to_lowercase();
    models
        .iter()
        .filter(|model| {
            let tasks = list(&model["tasks"]);
            if category != CATEGORIES[0] && !tasks.iter().any(|task| task == category) {
                return false;
            }
            let fields = ["name", "author", "description", "quant", "repo", "file"];
            let text = fields
                .iter()
                .map(|key| txt(&model[*key]))
                .chain(tasks.iter().map(txt))
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase();
            query.split_whitespace().all(|term| text.contains(term))
        })
        .collect()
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
        for m in models.iter().filter(|m| m["is_mmproj"] != true) {
            let id = txt(&m["id"]);
            let active = loaded(m);
            let text = m["is_mmproj"] != true && list(&m["modalities"]).iter().any(|v| v == "text");
            let native_text = text && m["engine"] == "native-vulkan";
            ui.push_id(id, |ui| {
                super::ui::card(ui, |ui| {
                    ui.label(RichText::new(id).size(17.).strong());
                    ui.horizontal_wrapped(|ui| {
                        let state = match txt(&m["residency"]) {
                            "active_gpu" | "co_resident" => "Loaded",
                            "warm_sleep" => "Unloaded",
                            "cold_catalog" => "On disk",
                            other => other,
                        };
                        ui.colored_label(if active { MINT } else { MUTED }, state);
                        ui.separator();
                        ui.strong(size(&m["size_bytes"]));
                        ui.weak(txt(&m["arch"]));
                        ui.weak(txt(&m["engine"]));
                    });
                    let quant = txt(&m["quant"]);
                    if !quant.is_empty() {
                        ui.add(egui::Label::new(RichText::new(format!("Quantization: {quant}")).small().color(MUTED)).truncate())
                            .on_hover_text(quant);
                    }
                    let draft = &self.status["active"]["draft_memory"];
                    let mtp = self.status["active"]["id"] == id && draft["mtp_loaded"] == true;
                    let dflash = self.status["active"]["id"] == id && draft["dflash_device_bytes"].is_number();
                    let companions = list(&m["companions"]);
                    if !companions.is_empty() || m["embedded_mtp"] == true || mtp || dflash {
                        ui.add_space(3.);
                        ui.horizontal_wrapped(|ui| {
                            ui.strong("Components");
                            if m["embedded_mtp"] == true {
                                ui.colored_label(LILAC, "MTP · built in");
                            }
                            if mtp {
                                ui.colored_label(MINT, "MTP loaded");
                            }
                            if dflash {
                                ui.colored_label(MINT, "DFlash loaded");
                            }
                        });
                        for file in models.iter().filter(|f| companions.contains(&f["id"])) {
                            self.component(ui, file);
                        }
                        ui.add_space(3.);
                    }
                    ui.horizontal_wrapped(|ui| {
                        if text && ui.add(super::ui::primary("Chat with this model")).clicked() {
                            self.choose_model(id.to_owned(), Intent::Select);
                        }
                        if ui.button(if active { "Unload" } else { "Load" }).clicked() {
                            if active {
                                self.post(Job::Update, &format!("models/{}/sleep", escape(id)), json!({}));
                            } else {
                                self.choose_model(id.to_owned(), Intent::Load);
                            }
                        }
                        if native_text && self.status["drive_available"] == true {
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
                        self.delete_button(ui, m);
                    });
                    self.confirm_delete(ui, m);
                    if native_text {
                        ui.collapsing(format!("Context window · {} tokens", m["requested_context"]), |ui| {
                            self.context_settings(ui, m)
                        });
                    }
                    if self.library.drive["model"] == id {
                        self.drive(ui, id);
                    }
                })
            });
        }
        let unmatched: Vec<_> = models
            .iter()
            .filter(|file| file["is_mmproj"] == true && !models.iter().any(|m| list(&m["companions"]).contains(&file["id"])))
            .collect();
        if !unmatched.is_empty() {
            ui.collapsing(format!("Unmatched components ({})", unmatched.len()), |ui| {
                ui.weak("These files cannot chat on their own. Place each beside its matching model and rescan.");
                for file in unmatched {
                    self.component(ui, file);
                }
            });
        }
    }

    fn component(&mut self, ui: &mut Ui, file: &Value) {
        let id = txt(&file["id"]);
        let kind = if file["arch"] == "dflash" {
            "DFlash"
        } else if id.to_ascii_lowercase().starts_with("mtp-") {
            "MTP"
        } else {
            "Projector"
        };
        ui.indent(id, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(LILAC, kind);
                ui.weak(size(&file["size_bytes"]));
                ui.label(id)
                    .on_hover_text(format!("{}\n{}", txt(&file["path"]), txt(&file["quant"])));
                self.delete_button(ui, file);
            });
            self.confirm_delete(ui, file);
        });
    }

    fn delete_button(&mut self, ui: &mut Ui, m: &Value) {
        let id = txt(&m["id"]);
        if ui.small_button("Delete…").clicked() {
            self.library.confirmation = format!("delete-{id}-{}", m["revision"]);
        }
    }

    fn confirm_delete(&mut self, ui: &mut Ui, m: &Value) {
        let id = txt(&m["id"]);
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
    }
    pub(super) fn context_settings(&mut self, ui: &mut Ui, model: &Value) {
        let id = txt(&model["id"]);
        let active = self.status["active"]["id"] == id;
        let saved = model["context_override"].as_u64().unwrap_or_default() as usize;
        let max = model["training_context"].as_u64().filter(|n| *n > 0).unwrap_or(262144).min(262144) as usize;
        let pending = self.busy(Job::Update) || self.busy(Job::Estimate);
        let context = self.library.context.entry(id.to_owned()).or_insert(saved);
        ui.horizontal_wrapped(|ui| {
            ui.strong("Context window");
            ui.weak(format!("Requested: {}", model["requested_context"]));
            if active {
                ui.colored_label(MINT, format!("Loaded: {}", self.status["active"]["max_ctx"]));
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(context, 0, "Default");
            for (value, label) in [(16384, "16K"), (65536, "64K"), (131072, "128K"), (250_000, "250K")] {
                if value <= max {
                    ui.selectable_value(context, value, label);
                }
            }
            if max >= 2048 {
                if *context == 0 {
                    if ui.button("Custom").clicked() {
                        *context = (model["requested_context"].as_u64().unwrap_or_default() as usize).clamp(2048, max);
                    }
                } else {
                    ui.add(egui::DragValue::new(context).range(2048..=max).speed(128));
                }
            }
        });
        let value = *context;
        ui.horizontal_wrapped(|ui| {
            if ui.add_enabled(!pending && value != saved, ui::primary("Save context")).clicked() {
                self.chat.estimate = Value::Null;
                self.post(Job::Update, "context", json!({"model":id,"context":value}));
            }
            ui.weak(format!("Maximum: {max} tokens"));
        });
        if loaded(model) && value != saved {
            ui.weak("Changing the effective context unloads this model.");
        }
    }

    fn drive(&mut self, ui: &mut Ui, id: &str) {
        let d = self.library.drive.clone();
        let active = list(&self.status["models"]).iter().any(|m| m["id"] == id && loaded(m));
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
        self.library.components.clear();
        self.get(Job::Files, &format!("hf/files?repo={}", escape(id)));
    }
    pub fn refresh_reviewed_files(&mut self) {
        if !self.library.files.is_null() {
            let repo = self.library.repo.clone();
            self.open_repo(&repo);
        }
    }
    pub fn hub(&mut self, ui: &mut Ui) {
        if self.busy(Job::Files) {
            ui.label("Looking up GGUF files…");
            return;
        }
        ui.horizontal_wrapped(|ui| {
            let width = ui.available_width() - if self.library.query.is_empty() { 150. } else { 220. };
            let response = ui.add(
                egui::TextEdit::singleline(&mut self.library.query)
                    .hint_text("Filter models or paste owner/repository")
                    .margin(egui::Margin::symmetric(10, 7))
                    .desired_width(width),
            );
            if response.changed() {
                self.library.results = Value::Null;
                self.library.files = Value::Null;
            }
            if !self.library.query.is_empty() && ui.button("Clear").clicked() {
                self.library.query.clear();
                self.library.results = Value::Null;
                self.library.files = Value::Null;
                response.request_focus();
            }
            if ui.button("Search online").clicked() || (response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))) {
                self.library.files = Value::Null;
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
        ui.horizontal_wrapped(|ui| {
            for (i, name) in CATEGORIES.iter().enumerate() {
                let label = if i == 0 && !self.library.query.trim().is_empty() {
                    "All"
                } else {
                    *name
                };
                if ui
                    .selectable_label(self.library.results.is_null() && self.library.category == i, label)
                    .clicked()
                {
                    self.library.category = i;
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
        let picks = curated_models(CATEGORIES[self.library.category], &self.library.query);
        if picks.is_empty() {
            ui::card(ui, |ui| {
                ui.heading("No matching models");
                ui.weak("Try another category or use Search online to look on Hugging Face.");
                if ui.button("Reset filters").clicked() {
                    self.library.query.clear();
                    self.library.category = 0;
                }
            });
        }
        let columns = if ui.available_width() >= 890. { 2 } else { 1 };
        for row in picks.chunks(columns) {
            ui.columns(columns, |cells| {
                for (cell, model) in cells.iter_mut().zip(row) {
                    ui::card(cell, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(txt(&model["name"])).strong().size(19.));
                            let params = &model["params"];
                            let count = params.as_str().map(str::to_owned).unwrap_or_else(|| params.to_string());
                            ui.colored_label(LILAC, format!("{count}B"));
                            ui.weak(txt(&model["author"]));
                        });
                        ui.vertical(|ui| {
                            if columns > 1 {
                                ui.set_min_height(2. * ui.text_style_height(&egui::TextStyle::Body));
                            }
                            ui.label(txt(&model["description"]));
                        });
                        let repo = txt(&model["repo"]);
                        ui.add(egui::Label::new(RichText::new(repo).small().color(MUTED)).truncate())
                            .on_hover_text(repo);
                        ui.horizontal(|ui| {
                            ui.colored_label(MINT, size(&model["size"]));
                            ui.weak(txt(&model["quant"]));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.button(RichText::new("Review files").color(MINT)).clicked() {
                                    self.open_repo(repo);
                                }
                            });
                        });
                    });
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
        ui.heading("Choose a model");
        ui.weak("Split models include every shard. Select optional components below to download them together.");
        let pending = self.busy(Job::Enqueue) || self.busy(Job::Destination);
        let mut selection = self.library.file_pick.clone();
        let unavailable = |file: &Value| {
            file["downloaded"] == true
                || list(&self.queue["downloads"]).iter().any(|job| {
                    job["repo"] == self.library.repo
                        && job["models_dir"] == self.queue["models_dir"]
                        && matches!(txt(&job["state"]), "running" | "queued" | "verifying")
                        && list(&job["files"]).iter().any(|part| part["path"] == file["path"])
                })
        };
        for components in [false, true] {
            if components && files.iter().any(|f| f["kind"] != "model" && f["path"].is_string()) {
                ui.add_space(8.);
                ui.strong("Optional components");
                ui.weak("Choose files made for your model. Compatibility is checked when it loads.");
            }
            for file in files.iter().filter(|f| (f["kind"] != "model") == components) {
                let Some(path) = file["path"].as_str() else { continue };
                let blocked = unavailable(file);
                let state = if file["downloaded"] == true {
                    " · On disk"
                } else if blocked {
                    " · In queue"
                } else {
                    ""
                };
                let label = format!("{}   ·   {}{state}", txt(&file["name"]), size(&file["size"]));
                if components {
                    let kind = match txt(&file["kind"]) {
                        "mtp" => "MTP",
                        "dflash" => "DFlash",
                        _ => "Projector",
                    };
                    let checked = self.library.components.entry(path.to_owned()).or_default();
                    ui.add_enabled(!pending && !blocked, egui::Checkbox::new(checked, format!("{kind}   ·   {label}")));
                } else {
                    let selected = selection.as_deref() == Some(path);
                    if ui
                        .add_enabled(!pending && !blocked, egui::Button::selectable(selected, label))
                        .clicked()
                    {
                        selection = (!selected).then(|| path.to_owned());
                    }
                }
            }
        }
        let selected: Vec<_> = files
            .iter()
            .filter(|file| {
                file["path"].as_str().is_some_and(|path| {
                    !unavailable(file) && (selection.as_deref() == Some(path) || self.library.components.get(path) == Some(&true))
                })
            })
            .collect();
        let total: u64 = selected.iter().filter_map(|file| file["size"].as_u64()).sum();
        let paths: Vec<_> = selected.iter().map(|file| txt(&file["path"])).collect();
        if !paths.is_empty() {
            ui.add_space(8.);
            let label = if pending {
                "Preparing download…".to_owned()
            } else {
                format!("Download selected · {}", size(&json!(total)))
            };
            if ui
                .add_enabled(!pending && self.queue["models_dir"].is_string(), super::ui::primary(label))
                .clicked()
            {
                self.post(
                    Job::Enqueue,
                    "hf/download",
                    json!({"repo":self.library.repo,"files":paths,"expected_dir":self.queue["models_dir"]}),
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
                            self.choose_model(id.clone(), Intent::Select);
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
    fn curated_search_respects_tasks_and_matches_across_fields() {
        assert!(curated_models("Coding", "liquid").is_empty());
        assert_eq!(curated_models("General", "liquid")[0]["name"], "LFM3");
        let found = curated_models("Vision", "  GOOGLE   e4b ");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0]["params"], "E4");
        assert!(curated_models("Top 10", "downloads").is_empty());
        assert_eq!(curated_models("Top 10", "   ")[0]["repo"], catalog()["picks"]["Top 10"][0]);
    }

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
