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
    confirmation: String,
    context: HashMap<String, usize>,
    examples: String,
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

impl Desktop {
    pub fn pick_folder(&mut self, destination: bool) {
        if let Some(path) = rfd::FileDialog::new().pick_folder() {
            self.post(
                Job::Update,
                if destination { "folders" } else { "folders/library" },
                json!({"path":path}),
            );
            self.page = Page::Library;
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
            if ui.button("Download location").clicked() {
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
                        txt(&m["residency"])
                    ));
                    ui.horizontal_wrapped(|ui| {
                        if !m["is_mmproj"].as_bool().unwrap_or(false) {
                            let op = if active { "sleep" } else { "load" };
                            if ui.button(if active { "Unload" } else { "Load" }).clicked() {
                                self.post(Job::Update, &format!("models/{}/{op}", escape(id)), json!({}));
                            }
                            if list(&m["modalities"]).iter().any(|v| v == "text") && ui.button("Chat").clicked() {
                                self.selected = id.to_owned();
                                self.page = Page::Chat;
                            }
                            if m["engine"] == "native-vulkan" && ui.button("Raptor Drive").clicked() {
                                self.post(Job::Drive, "drive", json!({"model":id,"action":"inspect"}));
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
        ui.separator();
        ui.label(format!(
            "Drive {}   ·   {}   ·   {}   ·   Pack {}",
            txt(&self.status["drive_version"]),
            txt(&d["family"]),
            txt(&d["source"]),
            d["pack_version"].as_str().unwrap_or("—")
        ));
        ui.add(
            egui::TextEdit::multiline(&mut self.library.examples)
                .desired_rows(2)
                .hint_text("Optional training examples for local builds"),
        );
        ui.horizontal_wrapped(|ui| {
            if ui.button("Check GitHub").clicked() {
                self.post(Job::Drive, "drive", json!({"model":id,"action":"check"}));
            }
            for (op, name) in [("build", "Build locally"), ("auto", "Restore automatic"), ("off", "Turn off")] {
                if ui.button(name).clicked() {
                    self.library.confirmation = format!("drive-{id}-{op}");
                }
            }
        });
        for pack in list(&d["offers"]) {
            if ui
                .button(format!(
                    "Download {}  ·  {}  ·  {} tok/s on code",
                    txt(&pack["version"]),
                    txt(&pack["gpu"]),
                    pack["code"]["output"]
                ))
                .clicked()
            {
                self.library.confirmation = format!("drive-{id}-{}", txt(&pack["sha256"]));
            }
        }
        if let Some(op) = self.library.confirmation.strip_prefix(&format!("drive-{id}-")) {
            ui.label("This replaces the saved drafter and unloads the model.");
            if ui.button("Confirm Drive change").clicked() {
                let body = if op.len() == 64 {
                    json!({"model":id,"action":"download","sha256":op})
                } else {
                    json!({"model":id,"action":op,"examples":self.library.examples})
                };
                self.library.confirmation.clear();
                self.post(Job::Drive, "drive", body);
            }
            if ui.button("Cancel").clicked() {
                self.library.confirmation.clear();
            }
        }
    }
    fn open_repo(&mut self, id: &str) {
        self.library.repo = id.to_owned();
        self.library.files = Value::Null;
        self.get(Job::Files, &format!("hf/files?repo={}", escape(id)));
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
        if !self.library.files.is_null() {
            if ui.button("←  Back to results").clicked() {
                self.library.files = Value::Null;
                return;
            }
            ui.heading(&self.library.repo);
            ui.weak(format!(
                "Download to {}. Split models include every shard.",
                txt(&self.queue["models_dir"])
            ));
            for file in list(&self.library.files["files"]).to_vec() {
                let Some(path) = file["path"].as_str() else { continue };
                ui.horizontal_wrapped(|ui| {
                    if file["downloaded"] == true {
                        ui.label("On disk");
                    } else if ui.button("Download").clicked() {
                        self.post(
                            Job::Update,
                            "hf/download",
                            json!({"repo":self.library.repo,"files":[path],"expected_dir":self.queue["models_dir"]}),
                        );
                        self.page = Page::Downloads;
                    }
                    ui.label(size(&file["size"]));
                    ui.label(path);
                });
            }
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
    pub fn downloads(&mut self, ui: &mut Ui) {
        if ui.button("Clear finished").clicked() {
            self.post(Job::Update, "hf/downloads/clear", json!({}));
        }
        for job in list(&self.queue["downloads"]).to_vec() {
            super::ui::card(ui, |ui| {
                ui.label(txt(&job["repo"]));
                let state = txt(&job["state"]);
                ui.label(format!("{}   ·   {} / {}", state, size(&job["done"]), size(&job["total"])));
                ui.add(egui::ProgressBar::new(
                    (job["done"].as_f64().unwrap_or_default() / job["total"].as_f64().unwrap_or(1.).max(1.)) as f32,
                ));
                if let Some(err) = job["error"].as_str() {
                    ui.colored_label(Color32::LIGHT_RED, err);
                }
                let op = match state {
                    "running" | "queued" | "verifying" => "cancel",
                    "failed" | "cancelled" | "canceled" | "error" | "paused" => "resume",
                    _ => return,
                };
                if ui.button(op).clicked() {
                    self.post(Job::Update, &format!("hf/downloads/{}/{op}", job["id"]), json!({}));
                }
            });
        }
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
}
