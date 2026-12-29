use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

// Qwen4's template rejects "medium" and uses "high" as its middle setting.
const EFFORTS: [(&str, &str, &str); 3] = [("Low", "low", "low"), ("Medium", "medium", "high"), ("High", "high", "xhigh")];

#[derive(Clone, Copy)]
pub(super) struct Generation {
    pub limit: Option<usize>,
    temperature: f32,
    top_p: f32,
    pub thinking: Option<bool>,
    effort: usize,
}

impl Default for Generation {
    fn default() -> Self {
        Self {
            limit: None,
            temperature: 0.7,
            top_p: 0.95,
            thinking: None,
            effort: 1,
        }
    }
}

struct Draft {
    id: String,
    model: String,
    input: String,
    system: String,
    attachment: Option<PathBuf>,
}

pub struct Chat {
    id: String,
    pub revision: u64,
    pub history: Value,
    messages: Vec<Value>,
    pub input: String,
    system: String,
    attachment: Option<PathBuf>,
    generation: HashMap<String, Generation>,
    search: String,
    drafts: Vec<Draft>,
    pub(super) focus_search: bool,
    pub(super) focus_draft: bool,
    pub estimate: Value,
    stats: String,
}
impl Default for Chat {
    fn default() -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            revision: 0,
            history: Value::Null,
            messages: vec![],
            input: String::new(),
            system: String::new(),
            attachment: None,
            generation: HashMap::new(),
            search: String::new(),
            drafts: Vec::new(),
            focus_search: false,
            focus_draft: false,
            estimate: Value::Null,
            stats: String::new(),
        }
    }
}

fn text(v: &Value) -> &str {
    let content = &v["content"];
    content.as_str().unwrap_or_else(|| txt(&content[0]["text"]))
}

fn attachment(path: &std::path::Path) -> anyhow::Result<Value> {
    let ext = path.extension().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
    if std::fs::metadata(path)?.len() > 32 * 1024 * 1024 {
        anyhow::bail!("Choose an attachment under 32 MiB");
    }
    let data = STANDARD.encode(std::fs::read(path)?);
    let filename = path.file_name().unwrap_or_default().to_string_lossy();
    Ok(match ext.as_str() {
        "png" | "jpg" | "jpeg" => json!({"type":"image_url","image_url":{"url":format!("data:image/{ext};base64,{data}")}}),
        "wav" | "mp3" | "flac" | "ogg" | "m4a" => json!({"type":"input_audio","input_audio":{"format":ext,"data":data}}),
        _ => json!({"type":"file","file":{"filename":filename,"file_data":format!("data:application/octet-stream;base64,{data}")}}),
    })
}

impl Chat {
    pub(super) fn generation(&mut self, model: &str) -> &mut Generation {
        self.generation.entry(model.to_owned()).or_default()
    }

    pub fn answer(&self) -> &str {
        self.messages.last().map(text).unwrap_or_default()
    }
    pub fn delta(&mut self, chunk: &Value) {
        if let Some(last) = self.messages.last_mut() {
            let delta = &chunk["choices"][0]["delta"];
            for (field, src) in [("content", "content"), ("reasoning", "reasoning_content")] {
                if let Some(add) = delta[src].as_str() {
                    if let Value::String(s) = &mut last[field] {
                        s.push_str(add);
                    }
                }
            }
        }
        if let Some(tokens) = chunk["usage"]["completion_tokens"].as_u64() {
            self.stats = format!("{} input  /  {tokens} output tokens", chunk["usage"]["prompt_tokens"]);
        }
        if let Some(speed) = chunk["timings"]["predicted_per_second"].as_f64() {
            self.stats.push_str(&format!("  ·  {speed:.1} tok/s"));
        }
        if chunk["choices"][0]["finish_reason"] == "length" {
            self.stats.push_str("  ·  Token limit reached");
        }
    }
    pub fn failed(&mut self) {
        if self.answer().is_empty() {
            self.messages.pop();
            if let Some(user) = self.messages.pop() {
                self.input = text(&user).to_owned();
            }
        }
    }
    fn reset(&mut self) {
        self.id = uuid::Uuid::new_v4().to_string();
        self.revision = 0;
        self.messages.clear();
        self.input.clear();
        self.stats.clear();
        self.attachment = None;
        self.system.clear();
        self.estimate = Value::Null;
    }
    fn leave(&mut self, model: &str) {
        let saved = list(&self.history).iter().find(|item| item["id"] == self.id);
        if !self.input.is_empty() || self.attachment.is_some() || self.system != saved.map(|item| txt(&item["system"])).unwrap_or_default()
        {
            self.drafts.push(Draft {
                id: self.id.clone(),
                model: model.to_owned(),
                input: std::mem::take(&mut self.input),
                system: std::mem::take(&mut self.system),
                attachment: self.attachment.take(),
            });
        }
        self.reset();
    }

    fn open(&mut self, id: &str, selected: &str) -> Option<String> {
        let current = self.id == id;
        if !current {
            self.leave(selected);
            self.id = id.to_owned();
        }
        let mut model = None;
        if let Some(item) = list(&self.history).iter().find(|item| item["id"] == id && item["deleted"] != true) {
            let revision = item["revision"].as_u64().unwrap_or_default();
            if current && revision <= self.revision {
                return None;
            }
            self.revision = revision;
            self.estimate = Value::Null;
            self.stats.clear();
            self.messages = list(&item["messages"]).to_vec();
            self.system = txt(&item["system"]).into();
            model = Some(txt(&item["model"]).to_owned());
        }
        if let Some(index) = self.drafts.iter().position(|d| d.id == id) {
            let draft = self.drafts.remove(index);
            self.input = draft.input;
            self.system = draft.system;
            self.attachment = draft.attachment;
            model = Some(draft.model);
        }
        model
    }

    pub(super) fn title(&self) -> &str {
        list(&self.history)
            .iter()
            .find(|v| v["id"] == self.id)
            .and_then(|v| v["title"].as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(if self.messages.is_empty() { "New chat" } else { "Chat" })
    }

    fn payload(&self, model: &str, native: Option<&Value>) -> Value {
        let settings = self.generation.get(model).copied().unwrap_or_default();
        let mut messages = Vec::new();
        if !self.system.trim().is_empty() {
            messages.push(json!({"role":"system","content":self.system}));
        }
        messages.extend(self.messages.iter().map(|m| json!({"role":m["role"],"content":m["content"]})));
        let mut req = json!({"model":model,"messages":messages,"stream":true,"stream_options":{"include_usage":true},
            "temperature":settings.temperature,"top_p":settings.top_p,"protect_context":native.is_some()});
        if let Some(limit) = settings.limit {
            req["max_tokens"] = json!(limit);
        }
        if let Some(on) = settings.thinking {
            req["chat_template_kwargs"] = json!({"enable_thinking":on});
            if on {
                let (_, standard, qwen4) = EFFORTS[settings.effort];
                req["reasoning_effort"] = json!(if native.is_some_and(|m| m["arch"] == "qwen4exp") {
                    qwen4
                } else {
                    standard
                });
            }
        }
        req
    }
}

impl Desktop {
    fn native_model(&self) -> Option<&Value> {
        list(&self.status["models"])
            .iter()
            .find(|m| m["id"] == self.selected && m["engine"] == "native-vulkan")
    }
    pub fn submit(&mut self) {
        if self.busy(Job::Chat) || self.busy(Job::Save) || self.selected.is_empty() || self.chat.input.trim().is_empty() {
            return;
        }
        self.choose_model(self.selected.clone(), Intent::Send);
    }

    pub(super) fn send_ready(&mut self) {
        let mut user = json!({"role":"user","content":self.chat.input.trim()});
        if let Some(path) = &self.chat.attachment {
            match attachment(path) {
                Ok(part) => {
                    user["content"] = json!([{"type":"text","text":self.chat.input.trim()},part]);
                }
                Err(e) => {
                    self.error = e.to_string();
                    return;
                }
            }
        }
        self.chat.messages.push(user);
        let req = self.chat.payload(&self.selected, self.native_model());
        self.chat
            .messages
            .push(json!({"role":"assistant","content":"","reasoning":"","model":self.selected}));
        self.chat.input.clear();
        self.chat.stats.clear();
        self.chat.estimate = Value::Null;
        self.request(Job::Chat, "POST", "chat/completions".into(), req, None);
    }
    pub fn save_chat(&mut self) {
        self.chat.attachment = None;
        let c = &self.chat;
        let title = c
            .messages
            .first()
            .map(text)
            .unwrap_or_default()
            .chars()
            .take(56)
            .collect::<String>();
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64;
        let record = json!({"id":c.id,"revision":c.revision,"updated":now,"model":self.selected,
            "title":title,"messages":c.messages,"system":c.system});
        self.request(Job::Save, "PUT", format!("ocak/chats/{}", c.id), record, None);
    }
    pub(super) fn can_switch_chat(&self) -> bool {
        !self.busy(Job::Chat) && !self.busy(Job::Save) && !self.busy(Job::Prepare) && self.switch.is_none()
    }

    pub(super) fn new_chat(&mut self) {
        egui::Popup::close_all(&self.ctx);
        self.chat.leave(&self.selected);
        self.chat.search.clear();
        self.chat.focus_search = false;
        self.chat.focus_draft = true;
        self.page = Page::Chat;
    }

    pub fn history(&mut self, ui: &mut Ui) {
        ui.add_enabled_ui(self.can_switch_chat(), |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Recent chats").strong().color(MUTED));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new("Ctrl+K").small().color(MUTED));
                });
            });
            let mut enter = false;
            ui.horizontal(|ui| {
                let clear = !self.chat.search.is_empty();
                let width = ui.available_width() - if clear { 56. } else { 12. };
                let search = ui.add(
                    egui::TextEdit::singleline(&mut self.chat.search)
                        .id(egui::Id::new("chat-search"))
                        .hint_text("Search title or model")
                        .margin(6)
                        .desired_width(width),
                );
                if std::mem::take(&mut self.chat.focus_search) {
                    search.request_focus();
                }
                enter = search.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.command);
                if search.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    self.chat.search.clear();
                }
                if clear && ui.button("×").on_hover_text("Clear search").clicked() {
                    self.chat.search.clear();
                    search.request_focus();
                }
            });
            let query = self.chat.search.trim().to_lowercase();
            let mut open = None;
            egui::ScrollArea::vertical()
                .id_salt("history")
                .min_scrolled_height(0.)
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 3.;
                    let history = list(&self.chat.history);
                    let mut found = false;
                    let mut row = |id: &str, title: &str, model: &str, draft: bool| {
                        let label = if draft {
                            RichText::new(format!("Draft · {title}")).color(MINT)
                        } else {
                            RichText::new(title)
                        };
                        let button = egui::Button::selectable(id == self.chat.id, label)
                            .min_size(egui::vec2(ui.available_width(), 32.))
                            .truncate();
                        let clicked = ui
                            .push_id(id, |ui| ui.add(button).on_hover_text(format!("{title}\n{model}")).clicked())
                            .inner;
                        if clicked || (enter && !found) {
                            open = Some(id.to_owned());
                        }
                        found = true;
                    };
                    for draft in self.chat.drafts.iter().rev() {
                        if history.iter().any(|v| v["id"] == draft.id) {
                            continue;
                        }
                        let title = draft.input.trim().lines().next().unwrap_or("New chat");
                        if matches_query(title, &draft.model, &query) {
                            row(&draft.id, title, &draft.model, true);
                        }
                    }
                    for item in history.iter().filter(|item| matches_search(item, &query)) {
                        let id = txt(&item["id"]);
                        let title = item["title"].as_str().unwrap_or("Saved conversation");
                        row(id, title, txt(&item["model"]), self.chat.drafts.iter().any(|d| d.id == id));
                    }
                    if !found && !self.chat.history.is_null() {
                        ui.weak(if query.is_empty() {
                            "No saved chats yet"
                        } else {
                            "No matching chats"
                        });
                    }
                });
            if let Some(id) = open {
                self.page = Page::Chat;
                if let Some(model) = self.chat.open(&id, &self.selected) {
                    if list(&self.status["models"]).iter().any(|m| m["id"] == model) {
                        self.selected = model;
                    }
                }
                self.chat.focus_draft = true;
            }
        });
    }
    pub fn conversation(&mut self, ui: &mut Ui) {
        let running = self.busy(Job::Chat);
        let idle = self.can_switch_chat() && !self.busy(Job::Update);
        ui.add_enabled_ui(idle, |ui| {
            ui.horizontal_wrapped(|ui| {
                if !self.selected.is_empty() {
                    egui::ComboBox::from_id_salt("model")
                        .width((ui.available_width() - if self.chat.revision > 0 { 248. } else { 135. }).min(480.))
                        .truncate()
                        .selected_text(&self.selected)
                        .show_ui(ui, |ui| {
                            let mut next = None;
                            for m in list(&self.status["models"]) {
                                if m["is_mmproj"] != true
                                    && list(&m["modalities"]).iter().any(|v| v == "text")
                                    && ui.selectable_label(m["id"] == self.selected, txt(&m["id"])).clicked()
                                {
                                    next = Some(txt(&m["id"]).to_owned());
                                }
                            }
                            if let Some(model) = next {
                                self.choose_model(model, Intent::Select);
                            }
                        })
                        .response
                        .on_hover_text(&self.selected);
                }
                let settings = ui.button("Model settings");
                egui::Popup::from_toggle_button_response(&settings)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .frame(egui::Frame::popup(ui.style()).inner_margin(14).corner_radius(12))
                    .width(490.)
                    .show(|ui| {
                        egui::ScrollArea::vertical()
                            .max_height(390.)
                            .show(ui, |ui| self.generation_settings(ui));
                    });
                if self.chat.revision > 0 {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let delete = ui.add(egui::Button::new(RichText::new("Delete chat").color(MUTED)).frame(false));
                        egui::Popup::from_toggle_button_response(&delete).width(280.).show(|ui| {
                            ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
                                ui.strong("Delete this chat?");
                                ui.label("The conversation and its draft will be removed. This cannot be undone.");
                                ui.horizontal(|ui| {
                                    if ui.button("Cancel").clicked() {
                                        ui.close();
                                    }
                                    if ui.button(RichText::new("Delete").color(Color32::LIGHT_RED)).clicked() {
                                        self.request(Job::Update, "DELETE", format!("ocak/chats/{}", self.chat.id), Value::Null, None);
                                        self.chat.reset();
                                        ui.close();
                                    }
                                });
                            });
                        });
                    });
                }
            });
        });
        let editor_id = egui::Id::new(("composer", &self.chat.id));
        let focused = ui.memory(|m| m.has_focus(editor_id));
        egui::TopBottomPanel::bottom("compose")
            .frame(
                egui::Frame::new()
                    .fill(ui::PANEL)
                    .stroke((1., if focused { MINT.gamma_multiply(0.65) } else { ui::EDGE }))
                    .corner_radius(18)
                    .inner_margin(14),
            )
            .show_separator_line(false)
            .show_inside(ui, |ui| {
                if !self.chat.stats.is_empty() {
                    ui.weak(&self.chat.stats);
                }
                if let Some(path) = &self.chat.attachment {
                    let name = path.file_name().unwrap_or_default().to_string_lossy();
                    ui.add(egui::Label::new(name.as_ref()).truncate()).on_hover_text(name.as_ref());
                }
                if !self.chat.estimate.is_null() {
                    ui.weak(format!(
                        "{} input tokens / {} context",
                        self.chat.estimate["tokens"], self.chat.estimate["context"]
                    ));
                }
                let submit = !egui::Popup::is_any_open(ui.ctx())
                    && !ui.memory(|m| m.has_focus(egui::Id::new("chat-search")))
                    && ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Enter));
                egui::ScrollArea::vertical().id_salt("draft-scroll").max_height(96.).show(ui, |ui| {
                    let editor = ui.add_enabled(
                        idle,
                        egui::TextEdit::multiline(&mut self.chat.input)
                            .id(editor_id)
                            .frame(false)
                            .hint_text("Message your model…")
                            .desired_rows(3)
                            .desired_width(f32::INFINITY),
                    );
                    if idle && std::mem::take(&mut self.chat.focus_draft) {
                        editor.request_focus();
                    }
                    if editor.changed() {
                        self.chat.estimate = Value::Null;
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    if running {
                        ui.spinner();
                        ui.label("Generating");
                        if ui.button("Stop").clicked() {
                            if let Some((_, h)) = self.jobs.iter().find(|(j, _)| *j == Job::Chat) {
                                h.abort();
                            }
                            self.generation += 1;
                            self.jobs.retain(|(j, _)| *j != Job::Chat);
                            if self.chat.answer().is_empty() {
                                self.chat.failed();
                            } else {
                                self.save_chat();
                            }
                            self.chat.stats = "Stopped".into();
                        }
                    } else {
                        let ready = idle && !self.selected.is_empty() && !self.chat.input.trim().is_empty();
                        if ui
                            .add_enabled(
                                idle,
                                egui::Button::new(if self.chat.attachment.is_some() {
                                    "Remove file"
                                } else {
                                    "Attach file"
                                }),
                            )
                            .clicked()
                            && self.chat.attachment.take().is_none()
                        {
                            self.chat.attachment = rfd::FileDialog::new().pick_file();
                        }
                        let can_count = idle && !self.busy(Job::Estimate) && !self.busy(Job::Update);
                        if let Some(model) = self.native_model().filter(|_| self.chat.attachment.is_none()) {
                            if ui.add_enabled(can_count, egui::Button::new("Count tokens")).clicked() {
                                let mut req = self.chat.payload(&self.selected, Some(model));
                                req["messages"]
                                    .as_array_mut()
                                    .unwrap()
                                    .push(json!({"role":"user","content":self.chat.input}));
                                self.post(Job::Estimate, "chat/estimate", req);
                            }
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(ready, ui::primary("Send").min_size(egui::vec2(78., 34.)).corner_radius(17))
                                .clicked()
                                || (submit && ready)
                            {
                                self.submit();
                            }
                            ui.weak("Ctrl+Enter");
                        });
                    }
                });
            });
        if self.chat.messages.is_empty() {
            self.welcome(ui);
        } else {
            egui::ScrollArea::vertical()
                .id_salt(&self.chat.id)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    ui.add_space(10.);
                    for (i, message) in self.chat.messages.iter().enumerate() {
                        let pending = running && i + 1 == self.chat.messages.len();
                        ui.push_id((&self.chat.id, i), |ui| message_bubble(ui, message, pending));
                    }
                    ui.add_space(10.);
                });
        }
    }

    fn generation_settings(&mut self, ui: &mut Ui) {
        if let Some(model) = self.native_model().cloned() {
            self.context_settings(ui, &model);
            ui.separator();
        }
        ui.strong("System instructions for this chat");
        egui::ScrollArea::vertical().id_salt("instructions").max_height(72.).show(ui, |ui| {
            ui.add(
                egui::TextEdit::multiline(&mut self.chat.system)
                    .desired_rows(3)
                    .desired_width(f32::INFINITY),
            );
        });
        if self.selected.is_empty() {
            ui.weak("Choose a model to configure its context and generation settings.");
            return;
        }
        let settings = self.chat.generation(&self.selected);
        ui.strong("Generation for this model");
        ui.horizontal_wrapped(|ui| {
            let mut limited = settings.limit.is_some();
            if ui.checkbox(&mut limited, "Limit reply length").changed() {
                settings.limit = limited.then_some(4096);
            }
            if let Some(limit) = &mut settings.limit {
                ui.add(egui::DragValue::new(limit).range(1..=usize::MAX).suffix(" tokens"));
            } else {
                ui.colored_label(MINT, "Use remaining context");
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Temperature");
            ui.add(egui::DragValue::new(&mut settings.temperature).speed(0.01).range(0.0..=2.0));
            ui.label("Top p");
            ui.add(egui::DragValue::new(&mut settings.top_p).speed(0.01).range(0.0..=1.0));
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Thinking");
            for (choice, name) in [(None, "Default"), (Some(true), "On"), (Some(false), "Off")] {
                ui.selectable_value(&mut settings.thinking, choice, name);
            }
            if settings.thinking == Some(true) {
                ui.spacing_mut().slider_width = 96.;
                ui.add(egui::Slider::new(&mut settings.effort, 0..=EFFORTS.len() - 1).show_value(false))
                    .on_hover_text("Reasoning effort: Low, Medium or High. Requires a model that supports effort.");
                ui.colored_label(MINT, EFFORTS[settings.effort].0);
            }
        });
    }

    fn welcome(&mut self, ui: &mut Ui) {
        let empty = self.selected.is_empty();
        let height = ui.available_height();
        let logo = if height > 350. { 108. } else { 62. };
        let content_height = logo + if empty { 134. } else { 80. };
        egui::ScrollArea::vertical()
            .id_salt("welcome")
            .min_scrolled_height(0.)
            .show(ui, |ui| {
                ui.add_space(((height - content_height) * 0.45).max(0.));
                ui.vertical_centered(|ui| {
                    ui::mark(ui, logo);
                    ui.heading(
                        RichText::new(if empty {
                            "Start a local chat"
                        } else {
                            "What would you like to work on?"
                        })
                        .size(26.),
                    );
                    if empty {
                        ui.weak("Add a folder of GGUF files or download a model from the Hub.");
                    } else if list(&self.status["models"]).iter().any(|m| m["id"] == self.selected && loaded(m)) {
                        ui.weak("Your model is ready. Type a message below.");
                    } else {
                        ui.weak("Send a message to load the selected model.");
                    }
                });
                if empty {
                    ui.add_space(8.);
                    ui.horizontal(|ui| {
                        let button = egui::vec2(160., 38.);
                        ui.add_space((ui.available_width() - ui.spacing().item_spacing.x) / 2. - button.x);
                        if ui.add_sized(button, ui::primary("Explore Model Hub")).clicked() {
                            self.page = Page::Hub;
                        }
                        if ui.add_sized(button, egui::Button::new("Add a model folder")).clicked() {
                            self.pick_folder(false);
                        }
                    });
                }
            });
    }
}

fn message_bubble(ui: &mut Ui, message: &Value, pending: bool) {
    let outgoing = message["role"] == "user";
    let edge = if outgoing { egui::Align::Max } else { egui::Align::Min };
    let mut corners = egui::CornerRadius::same(19);
    let fill = if outgoing {
        corners.se = 5;
        Color32::from_rgb(12, 101, 205)
    } else {
        corners.sw = 5;
        Color32::from_rgb(34, 46, 60)
    };
    let body = text(message);
    let width = (ui.available_width() * 0.82).min(780.);
    ui.with_layout(egui::Layout::top_down(edge), |ui| {
        ui.spacing_mut().item_spacing.y = 3.;
        egui::Frame::new()
            .fill(fill)
            .corner_radius(corners)
            .inner_margin(egui::Margin::symmetric(16, 11))
            .show(ui, |ui| {
                ui.set_max_width(width - 32.);
                if !txt(&message["reasoning"]).is_empty() {
                    ui.collapsing("Reasoning", |ui| ui.label(txt(&message["reasoning"])));
                }
                if message["content"].is_array() {
                    ui.label(RichText::new("File attached").small().color(Color32::WHITE));
                }
                if body.is_empty() {
                    ui.label(if pending { "…" } else { "No message text" });
                } else {
                    ui.add(
                        egui::Label::new(RichText::new(body).size(16.).color(Color32::WHITE))
                            .halign(egui::Align::Min)
                            .wrap()
                            .selectable(true),
                    );
                }
            });
        if !body.is_empty() {
            copy_message(ui, body);
        }
    });
}

fn copy_message(ui: &mut Ui, body: &str) {
    let (rect, response) = ui.allocate_exact_size(egui::Vec2::splat(24.), egui::Sense::click());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, "Copy message"));
    let now = ui.input(|i| i.time);
    if response.clicked() {
        ui.ctx().copy_text(body.to_owned());
        ui.data_mut(|d| d.insert_temp(response.id, now));
        ui.ctx().request_repaint_after(Duration::from_secs(1));
    }
    let copied = ui.data(|d| d.get_temp::<f64>(response.id)).is_some_and(|at| now - at < 1.);
    let hover = response.hovered() || response.has_focus();
    if hover {
        ui.painter().rect_filled(rect, 7, ui::EDGE);
    }
    let at = |x, y| rect.center() + egui::vec2(x, y);
    if copied {
        ui.painter()
            .add(egui::Shape::line(vec![at(-6., 0.), at(-2., 4.), at(6., -5.)], (1.8, MINT)));
    } else {
        let stroke = egui::Stroke::new(1.4_f32, if hover { MINT } else { MUTED });
        ui.painter().rect_stroke(
            egui::Rect::from_min_max(at(-2., -3.), at(6., 6.)),
            2,
            stroke,
            egui::StrokeKind::Middle,
        );
        ui.painter()
            .add(egui::Shape::line(vec![at(-5., 3.), at(-5., -6.), at(3., -6.)], stroke));
    }
    response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(if copied { "Copied" } else { "Copy message" });
}

fn matches_search(item: &Value, query: &str) -> bool {
    item["deleted"] != true && matches_query(txt(&item["title"]), txt(&item["model"]), query)
}

fn matches_query(title: &str, model: &str, query: &str) -> bool {
    query.is_empty() || title.to_lowercase().contains(query) || model.to_lowercase().contains(query)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switching_between_new_and_saved_chats_restores_each_draft() {
        let mut chat = Chat {
            input: "first draft".into(),
            attachment: Some("example.txt".into()),
            system: "Be concise".into(),
            history: json!([{"id":"saved","revision":1,"title":"Plan","model":"two","messages":[{"role":"assistant","content":"Hello"}]}]),
            ..Default::default()
        };
        let first = chat.id.clone();
        assert_eq!(chat.open("saved", "one").as_deref(), Some("two"));
        assert!(chat.input.is_empty() && chat.attachment.is_none());
        assert_eq!(chat.title(), "Plan");
        chat.input = "follow-up".into();
        chat.leave("two");
        assert_eq!(chat.open(&first, "two").as_deref(), Some("one"));
        assert_eq!(chat.input, "first draft");
        assert_eq!(chat.system, "Be concise");
        assert_eq!(chat.attachment, Some("example.txt".into()));
        assert_eq!(chat.open("saved", "one").as_deref(), Some("two"));
        assert_eq!(chat.input, "follow-up");
        assert_eq!(chat.answer(), "Hello");
        assert_eq!(chat.drafts.len(), 1);
        chat.history[0]["revision"] = json!(2);
        chat.history[0]["messages"][0]["content"] = json!("Updated");
        chat.open("saved", "two");
        assert_eq!(chat.answer(), "Updated");
        assert_eq!(chat.input, "follow-up");
    }

    #[test]
    fn conversation_sends_only_the_visible_answer_and_protects_native_context() {
        let mut chat = Chat {
            system: "Be concise".into(),
            messages: vec![
                json!({"role":"user","content":"test"}),
                json!({"role":"assistant","content":"","reasoning":""}),
            ],
            ..Default::default()
        };
        chat.generation("local").thinking = Some(false);
        chat.delta(&json!({"choices":[{"delta":{"reasoning_content":"private","content":"hello"}}]}));
        chat.delta(&json!({"choices":[{"delta":{"content":"!"}}]}));
        let body = chat.payload("local", Some(&json!({})));
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][2], json!({"role":"assistant","content":"hello!"}));
        assert_eq!(body["protect_context"], true);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(chat.payload("remote", None)["protect_context"], false);
        chat.reset();
        assert!(chat.messages.is_empty() && chat.system.is_empty());
    }

    #[test]
    fn default_replies_have_no_token_cap_and_custom_limits_are_per_model() {
        let mut chat = Chat::default();
        for native in [Some(&json!({})), None] {
            let request = chat.payload("local", native);
            assert!(request.get("max_tokens").is_none() && request.get("max_completion_tokens").is_none());
            assert_eq!(request["protect_context"], native.is_some());
        }
        chat.generation("local").limit = Some(5000);
        chat.reset();
        assert_eq!(chat.payload("local", Some(&json!({})))["max_tokens"], 5000);
        assert!(chat.payload("other", Some(&json!({}))).get("max_tokens").is_none());
        chat.generation("local").limit = None;
        assert!(chat.payload("local", Some(&json!({}))).get("max_tokens").is_none());
    }

    #[test]
    fn effort_only_applies_when_thinking_is_on_and_never_caps_the_reply() {
        let mut chat = Chat::default();
        for (index, effort) in ["low", "medium", "high"].iter().enumerate() {
            let settings = chat.generation("local");
            settings.thinking = Some(true);
            settings.effort = index;
            let request = chat.payload("local", Some(&json!({"arch":"muse"})));
            assert_eq!(request["reasoning_effort"], *effort);
            let qwen = chat.payload("local", Some(&json!({"arch":"qwen4exp"})));
            assert_eq!(qwen["reasoning_effort"], ["low", "high", "xhigh"][index]);
            assert_eq!(request["chat_template_kwargs"]["enable_thinking"], true);
            assert!(request.get("max_tokens").is_none());
        }
        chat.generation("local").thinking = Some(false);
        assert!(chat.payload("local", Some(&json!({}))).get("reasoning_effort").is_none());
        assert!(chat.payload("other", Some(&json!({}))).get("reasoning_effort").is_none());
    }

    #[test]
    fn history_search_matches_title_or_model_but_not_deleted_chats() {
        let mut item = json!({"title":"Rust project","model":"Muse Glimmer"});
        assert!(matches_search(&item, "rust"));
        assert!(matches_search(&item, "glimmer"));
        assert!(!matches_search(&item, "other"));
        item["deleted"] = json!(true);
        assert!(!matches_search(&item, ""));
    }

    #[test]
    fn failed_turn_restores_draft() {
        let mut chat = Chat {
            messages: vec![json!({"role":"user","content":"keep me"}), json!({"role":"assistant","content":""})],
            ..Default::default()
        };
        chat.failed();
        assert_eq!(chat.input, "keep me");
        assert!(chat.messages.is_empty());
    }
}
