use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Chat {
    id: String,
    pub revision: u64,
    pub history: Value,
    messages: Vec<Value>,
    pub input: String,
    system: String,
    attachment: Option<PathBuf>,
    pub limit: usize,
    temperature: f32,
    top_p: f32,
    pub thinking: Option<bool>,
    pub estimate: Value,
    stats: String,
    confirm: bool,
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
            limit: 2048,
            temperature: 0.7,
            top_p: 0.95,
            thinking: None,
            estimate: Value::Null,
            stats: String::new(),
            confirm: false,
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
        self.confirm = false;
        self.system.clear();
        self.estimate = Value::Null;
    }
    fn payload(&self, model: &str, native: bool) -> Value {
        let mut messages = Vec::new();
        if !self.system.trim().is_empty() {
            messages.push(json!({"role":"system","content":self.system}));
        }
        messages.extend(self.messages.iter().map(|m| json!({"role":m["role"],"content":m["content"]})));
        let mut req = json!({"model":model,"messages":messages,"stream":true,"stream_options":{"include_usage":true},
            "temperature":self.temperature,"top_p":self.top_p,"max_tokens":self.limit,"protect_context":native});
        if let Some(on) = self.thinking {
            req["chat_template_kwargs"] = json!({"enable_thinking":on});
        }
        req
    }
}

impl Desktop {
    fn native(&self) -> bool {
        list(&self.status["models"])
            .iter()
            .any(|m| m["id"] == self.selected && m["engine"] == "native-vulkan")
    }
    pub fn submit(&mut self) {
        if self.busy(Job::Chat) || self.busy(Job::Save) || self.selected.is_empty() || self.chat.input.trim().is_empty() {
            return;
        }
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
        let req = self.chat.payload(&self.selected, self.native());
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
    pub fn history(&mut self, ui: &mut Ui) {
        ui.add_enabled_ui(!self.busy(Job::Chat) && !self.busy(Job::Save), |ui| {
            if ui.button("+  New chat").clicked() {
                self.chat.reset();
                self.page = Page::Chat;
            }
            ui.add_space(14.);
            ui.label(RichText::new("RECENT").small().color(MUTED));
            egui::ScrollArea::vertical().id_salt("history").show(ui, |ui| {
                for item in list(&self.chat.history).iter().filter(|v| v["deleted"] != true) {
                    let title = item["title"].as_str().unwrap_or("Saved conversation");
                    if ui
                        .add(egui::Button::selectable(item["id"] == self.chat.id, title).truncate())
                        .clicked()
                    {
                        let item = item.clone();
                        self.chat.reset();
                        self.chat.id = txt(&item["id"]).into();
                        self.chat.revision = item["revision"].as_u64().unwrap_or_default();
                        self.chat.messages = list(&item["messages"]).to_vec();
                        self.chat.system = txt(&item["system"]).into();
                        if list(&self.status["models"]).iter().any(|m| m["id"] == item["model"]) {
                            self.selected = txt(&item["model"]).into();
                        }
                        self.page = Page::Chat;
                        break;
                    }
                }
            });
        });
    }
    pub fn conversation(&mut self, ui: &mut Ui) {
        let running = self.busy(Job::Chat);
        let idle = !running && !self.busy(Job::Save);
        ui.add_enabled_ui(idle, |ui| {
            ui.horizontal_wrapped(|ui| {
                egui::ComboBox::from_id_salt("model")
                    .width(340.)
                    .selected_text(if self.selected.is_empty() {
                        "Select a model"
                    } else {
                        &self.selected
                    })
                    .show_ui(ui, |ui| {
                        for m in list(&self.status["models"]) {
                            if list(&m["modalities"]).iter().any(|v| v == "text") {
                                ui.selectable_value(&mut self.selected, txt(&m["id"]).to_owned(), txt(&m["id"]));
                            }
                        }
                    });
                if self.chat.revision > 0 && ui.button("Delete chat").clicked() {
                    self.chat.confirm = true;
                }
                if self.chat.confirm {
                    if ui.button("Confirm deletion").clicked() {
                        self.request(Job::Update, "DELETE", format!("ocak/chats/{}", self.chat.id), Value::Null, None);
                        self.chat.reset();
                    }
                    if ui.button("Cancel").clicked() {
                        self.chat.confirm = false;
                    }
                }
            });
            ui.collapsing("Generation settings", |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut self.chat.system)
                        .desired_rows(2)
                        .hint_text("System instructions")
                        .desired_width(f32::INFINITY),
                );
                ui.horizontal_wrapped(|ui| {
                    ui.label("Output limit");
                    ui.add(egui::DragValue::new(&mut self.chat.limit).range(1..=131072));
                    ui.label("Temperature");
                    ui.add(egui::DragValue::new(&mut self.chat.temperature).speed(0.01).range(0.0..=2.0));
                    ui.label("Top p");
                    ui.add(egui::DragValue::new(&mut self.chat.top_p).speed(0.01).range(0.0..=1.0));
                });
                ui.horizontal(|ui| {
                    ui.label("Thinking");
                    for (choice, name) in [(None, "Default"), (Some(true), "On"), (Some(false), "Off")] {
                        ui.selectable_value(&mut self.chat.thinking, choice, name);
                    }
                });
            });
        });
        ui.separator();
        egui::TopBottomPanel::bottom("compose").show_inside(ui, |ui| {
            ui.add_space(10.);
            if !self.chat.stats.is_empty() {
                ui.weak(&self.chat.stats);
            }
            if let Some(path) = &self.chat.attachment {
                ui.label(path.file_name().unwrap_or_default().to_string_lossy());
            }
            if !self.chat.estimate.is_null() {
                ui.weak(format!(
                    "{} input tokens / {} context",
                    self.chat.estimate["tokens"], self.chat.estimate["context"]
                ));
            }
            let submit = ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Enter));
            ui.add_enabled(
                idle,
                egui::TextEdit::multiline(&mut self.chat.input)
                    .hint_text("Message your model…")
                    .desired_rows(3)
                    .desired_width(f32::INFINITY),
            );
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
                        .add_enabled(ready, egui::Button::new(RichText::new("  Send  ").strong().color(INK)).fill(MINT))
                        .clicked()
                        || (submit && ready)
                    {
                        self.submit();
                    }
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
                    if self.native() && self.chat.attachment.is_none() && ui.button("Count tokens").clicked() {
                        let mut req = self.chat.payload(&self.selected, true);
                        req["messages"]
                            .as_array_mut()
                            .unwrap()
                            .push(json!({"role":"user","content":self.chat.input}));
                        self.post(Job::Estimate, "chat/estimate", req);
                    }
                    ui.weak("Ctrl+Enter to send");
                }
            });
        });
        if self.chat.messages.is_empty() {
            ui.add_space(ui.available_height() * 0.2);
            ui.vertical_centered(|ui| {
                super::ui::mark(ui, 64.);
                ui.heading("What would you like to work on?");
                if self.selected.is_empty() {
                    ui.weak("Choose a local GGUF or explore the model catalog.");
                    if ui.button("Add a model folder").clicked() {
                        self.pick_folder(false);
                    }
                    if ui.button("Explore Model Hub").clicked() {
                        self.page = Page::Hub;
                    }
                } else {
                    ui.weak("The selected model loads when you send your first message.");
                }
            });
        } else {
            egui::ScrollArea::vertical().stick_to_bottom(true).show(ui, |ui| {
                for (i, m) in self.chat.messages.iter().enumerate() {
                    ui.push_id(i, |ui| {
                        ui.add_space(12.);
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(if m["role"] == "assistant" { "RAPTORLLM" } else { "YOU" })
                                    .color(MINT)
                                    .strong(),
                            );
                            if ui.small_button("Copy").clicked() {
                                self.ctx.copy_text(text(m).to_owned());
                            }
                        });
                        if !txt(&m["reasoning"]).is_empty() {
                            ui.collapsing("Reasoning", |ui| ui.label(txt(&m["reasoning"])));
                        }
                        if m["content"].is_array() {
                            ui.weak("File attached");
                        }
                        ui.add(egui::Label::new(text(m)).wrap().selectable(true));
                    });
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversation_sends_only_the_visible_answer_and_protects_native_context() {
        let mut chat = Chat {
            system: "Be concise".into(),
            thinking: Some(false),
            messages: vec![
                json!({"role":"user","content":"test"}),
                json!({"role":"assistant","content":"","reasoning":""}),
            ],
            ..Default::default()
        };
        chat.delta(&json!({"choices":[{"delta":{"reasoning_content":"private","content":"hello"}}]}));
        chat.delta(&json!({"choices":[{"delta":{"content":"!"}}]}));
        let body = chat.payload("local", true);
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][2], json!({"role":"assistant","content":"hello!"}));
        assert_eq!(body["protect_context"], true);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(chat.payload("remote", false)["protect_context"], false);
        chat.reset();
        assert!(chat.messages.is_empty() && chat.system.is_empty());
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
