use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

// Qwen4's template rejects "medium" and uses "high" as its middle setting.
const EFFORTS: [(&str, &str, &str); 3] = [("Low", "low", "low"), ("Medium", "medium", "high"), ("High", "high", "xhigh")];

#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub(super) struct Generation {
    pub limit: Option<usize>,
    temperature: f32,
    top_p: f32,
    top_k: Option<usize>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    seed: Option<i64>,
    stop: String,
    pub thinking: Option<bool>,
    effort: usize,
}

impl Default for Generation {
    fn default() -> Self {
        Self {
            limit: None,
            temperature: 0.7,
            top_p: 0.95,
            top_k: None,
            min_p: None,
            repeat_penalty: None,
            presence_penalty: None,
            frequency_penalty: None,
            seed: None,
            stop: String::new(),
            thinking: None,
            effort: 1,
        }
    }
}

impl Generation {
    pub(super) fn benchmark() -> Self {
        Self {
            limit: Some(96),
            temperature: 0.0,
            top_p: 1.0,
            top_k: Some(1),
            min_p: Some(0.0),
            repeat_penalty: Some(1.0),
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            seed: Some(0),
            thinking: Some(false),
            ..Self::default()
        }
    }
}

struct Draft {
    id: String,
    model: String,
    input: String,
    system: String,
    attachments: Vec<PathBuf>,
}

struct QueuedPrompt {
    chat_id: String,
    model: String,
    text: String,
}

#[derive(Clone, Copy)]
enum MessageAction {
    Edit(usize),
    Retry(usize),
    Regenerate(usize),
    Continue(usize),
    Delete(usize),
    Branch(usize),
}

#[cfg(feature = "blood")]
fn message_roles(source: &[Value]) -> Vec<u8> {
    source
        .iter()
        .map(|m| u8::from(m["role"] == "user") | (u8::from(m["role"] == "assistant") << 1) | (u8::from(m["content"].is_array()) << 2))
        .collect()
}

#[cfg(feature = "blood")]
fn prepare_message_action(source: &[Value], action: MessageAction) -> Result<(Vec<Value>, Option<String>, bool), &'static str> {
    #[repr(C)]
    #[derive(Default)]
    struct Edit {
        keep: usize,
        input: usize,
        remove: bool,
        send: bool,
        continuation: bool,
    }
    unsafe extern "C" {
        fn raptor_chat_edit(kind: u32, index: usize, rows: *const u8, n: usize, edit: &mut Edit) -> u32;
    }
    let (kind, index) = match action {
        MessageAction::Edit(i) => (0, i),
        MessageAction::Retry(i) => (1, i),
        MessageAction::Regenerate(i) => (2, i),
        MessageAction::Continue(i) => (3, i),
        MessageAction::Delete(i) => (4, i),
        MessageAction::Branch(i) => (5, i),
    };
    let rows = message_roles(source);
    let mut edit = Edit::default();
    match raptor_blood::checked(unsafe { raptor_chat_edit(kind, index, rows.as_ptr(), rows.len(), &mut edit) }) {
        0 => {}
        1 => return Err("Message no longer exists."),
        2 => return Err("Editing an attached message is unavailable; the original remains unchanged."),
        3 => return Err("Regenerate applies only to the latest assistant response."),
        4 => return Err("Retry requires a preceding text-only message; the original remains unchanged."),
        _ => unreachable!("invalid chat action"),
    }
    let input = if edit.continuation {
        Some("Continue.".into())
    } else {
        source.get(edit.input).map(|m| text(m).to_owned())
    };
    let mut messages = source[..edit.keep].to_vec();
    if edit.remove {
        messages.remove(index);
    }
    Ok((messages, input, edit.send))
}

#[cfg(not(feature = "blood"))]
fn prepare_message_action(source: &[Value], action: MessageAction) -> Result<(Vec<Value>, Option<String>, bool), &'static str> {
    let index = match action {
        MessageAction::Edit(i)
        | MessageAction::Retry(i)
        | MessageAction::Regenerate(i)
        | MessageAction::Continue(i)
        | MessageAction::Delete(i)
        | MessageAction::Branch(i) => i,
    };
    if index >= source.len() {
        return Err("Message no longer exists.");
    }
    let mut messages = source.to_vec();
    let mut input = None;
    let mut send = false;
    match action {
        MessageAction::Edit(i) => {
            if messages[i]["content"].is_array() {
                return Err("Editing an attached message is unavailable; the original remains unchanged.");
            }
            input = Some(text(&messages[i]).to_owned());
            messages.truncate(i);
        }
        MessageAction::Retry(i) | MessageAction::Regenerate(i) => {
            if matches!(action, MessageAction::Regenerate(_))
                && messages.iter().rposition(|message| message["role"] == "assistant") != Some(i)
            {
                return Err("Regenerate applies only to the latest assistant response.");
            }
            if i == 0 || messages[i - 1]["role"] != "user" || messages[i - 1]["content"].is_array() {
                return Err("Retry requires a preceding text-only message; the original remains unchanged.");
            }
            input = Some(text(&messages[i - 1]).to_owned());
            messages.truncate(i - 1);
            send = true;
        }
        MessageAction::Continue(i) => {
            messages.truncate(i + 1);
            input = Some("Continue.".into());
            send = true;
        }
        MessageAction::Delete(i) => {
            messages.remove(i);
        }
        MessageAction::Branch(i) => messages.truncate(i + 1),
    }
    Ok((messages, input, send))
}

pub struct Chat {
    id: String,
    pub revision: u64,
    pub history: Value,
    history_cursor: Option<String>,
    history_has_more: bool,
    pending_history_open: Option<String>,
    messages: Vec<Value>,
    pub input: String,
    system: String,
    attachments: Vec<PathBuf>,
    pub(super) recent_files: Vec<PathBuf>,
    attachment_revision: u64,
    sent_attachments: Option<(String, u64)>,
    clipboard_files: Vec<tempfile::NamedTempFile>,
    thumbnails: HashMap<PathBuf, Option<egui::TextureHandle>>,
    project_files: Vec<PathBuf>,
    project_folder: Option<PathBuf>,
    pub(super) generation: HashMap<String, Generation>,
    preset_name: String,
    prompts: std::collections::VecDeque<QueuedPrompt>,
    pending_action: Option<MessageAction>,
    search: String,
    drafts: Vec<Draft>,
    pub(super) focus_search: bool,
    pub(super) focus_draft: bool,
    pub estimate: Value,
    pub(super) stats: String,
}
impl Default for Chat {
    fn default() -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            revision: 0,
            history: Value::Null,
            history_cursor: None,
            history_has_more: false,
            pending_history_open: None,
            messages: vec![],
            input: String::new(),
            system: String::new(),
            attachments: Vec::new(),
            recent_files: Vec::new(),
            attachment_revision: 0,
            sent_attachments: None,
            clipboard_files: Vec::new(),
            thumbnails: HashMap::new(),
            project_files: Vec::new(),
            project_folder: None,
            generation: HashMap::new(),
            preset_name: String::new(),
            prompts: std::collections::VecDeque::new(),
            pending_action: None,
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
    use std::io::Read;
    let ext = path.extension().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.take(MAX_ATTACHMENT_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_ATTACHMENT_BYTES {
        anyhow::bail!("Choose an attachment at most 32 MiB");
    }
    let binary_format = matches!(
        ext.as_str(),
        "png"
            | "jpg"
            | "jpeg"
            | "wav"
            | "mp3"
            | "flac"
            | "ogg"
            | "m4a"
            | "pdf"
            | "docx"
            | "xlsx"
            | "pptx"
            | "odt"
            | "ods"
            | "odp"
            | "epub"
            | "doc"
            | "xls"
            | "ppt"
    );
    let utf16 = bytes.starts_with(&[0xff, 0xfe]) || bytes.starts_with(&[0xfe, 0xff]);
    if !binary_format && !utf16 && bytes.contains(&0) {
        anyhow::bail!("{}: unsupported binary file", path.display());
    }
    let data = STANDARD.encode(bytes);
    let filename = path.file_name().unwrap_or_default().to_string_lossy();
    Ok(match ext.as_str() {
        "png" | "jpg" | "jpeg" => {
            json!({"type":"image_url","image_url":{"url":format!("data:image/{};base64,{data}", if ext == "jpg" { "jpeg" } else { &ext })}})
        }
        "wav" | "mp3" | "flac" | "ogg" | "m4a" => json!({"type":"input_audio","input_audio":{"format":ext,"data":data}}),
        _ => json!({"type":"file","file":{"filename":filename,"file_data":format!("data:application/octet-stream;base64,{data}")}}),
    })
}

const MAX_ATTACHMENTS: usize = 8;
const MAX_ATTACHMENT_BYTES: u64 = 32 * 1024 * 1024;

pub(super) fn durable_recent(path: &std::path::Path) -> bool {
    match (path.canonicalize(), std::env::temp_dir().canonicalize()) {
        (Ok(path), Ok(temp)) => !path.starts_with(temp),
        _ => false,
    }
}

fn validate_attachments(paths: &[PathBuf]) -> anyhow::Result<()> {
    if paths.len() > MAX_ATTACHMENTS {
        anyhow::bail!("Choose at most {MAX_ATTACHMENTS} files");
    }
    let mut total = 0u64;
    for path in paths {
        let meta = std::fs::metadata(path)?;
        if !meta.is_file() {
            anyhow::bail!("{} is not a file", path.display());
        }
        total = total.saturating_add(meta.len());
        if total > MAX_ATTACHMENT_BYTES {
            anyhow::bail!("Attachments must total at most 32 MiB");
        }
    }
    Ok(())
}

fn clipboard_png() -> anyhow::Result<tempfile::NamedTempFile> {
    use image::ImageEncoder;
    let image = arboard::Clipboard::new()?.get_image()?;
    let width = u32::try_from(image.width)?;
    let height = u32::try_from(image.height)?;
    let bytes = image
        .width
        .checked_mul(image.height)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| anyhow::anyhow!("Clipboard image dimensions are too large"))?;
    if bytes > MAX_ATTACHMENT_BYTES as usize || image.bytes.len() != bytes {
        anyhow::bail!("Clipboard image must be at most 32 MiB uncompressed");
    }
    let mut file = tempfile::Builder::new().prefix("raptor-image-").suffix(".png").tempfile()?;
    image::codecs::png::PngEncoder::new(file.as_file_mut()).write_image(&image.bytes, width, height, image::ExtendedColorType::Rgba8)?;
    Ok(file)
}

fn thumbnail(ctx: &egui::Context, path: &std::path::Path) -> Option<egui::TextureHandle> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if !matches!(ext.as_str(), "png" | "jpg" | "jpeg") {
        return None;
    }
    let mut reader = image::ImageReader::open(path).ok()?.with_guessed_format().ok()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(4096);
    limits.max_image_height = Some(4096);
    limits.max_alloc = Some(64 * 1024 * 1024);
    reader.limits(limits);
    let image = reader.decode().ok()?.thumbnail(48, 48).to_rgba8();
    let size = [image.width() as usize, image.height() as usize];
    let pixels = egui::ColorImage::from_rgba_unmultiplied(size, image.as_raw());
    Some(ctx.load_texture("attachment-preview", pixels, egui::TextureOptions::LINEAR))
}

impl Chat {
    pub(super) fn cancel_history_open(&mut self) {
        self.pending_history_open = None;
    }

    pub(super) fn history_page(&mut self, page: Value, append: bool) {
        let live: Vec<_> = list(&page).iter().filter(|item| item["deleted"] != true).collect();
        self.history_has_more = live.len() == 200;
        self.history_cursor = live.last().and_then(|item| item["_history_cursor"].as_str()).map(str::to_owned);
        if append {
            let mut records = list(&self.history).to_vec();
            for item in list(&page) {
                if let Some(index) = records.iter().position(|existing| existing["id"] == item["id"]) {
                    records[index] = item.clone();
                } else {
                    records.push(item.clone());
                }
            }
            self.history = json!(records);
        } else {
            self.history = page;
        }
        self.prune_deleted_drafts();
    }

    pub(super) fn saved_attachments(&mut self, saved_id: &str) {
        if self.sent_attachments.as_ref().is_some_and(|(id, _)| id == saved_id) {
            if let Some((id, revision)) = self.sent_attachments.take() {
                if self.id != id || self.attachment_revision != revision {
                    return;
                }
                self.attachments.clear();
                self.attachment_revision = self.attachment_revision.wrapping_add(1);
            }
        }
    }

    pub(super) fn restore_drafts(&mut self, drafts: Vec<super::drafts::Draft>) {
        for draft in drafts {
            if draft.id != self.id && !self.drafts.iter().any(|existing| existing.id == draft.id) {
                self.drafts.push(Draft {
                    id: draft.id,
                    model: draft.model,
                    input: draft.input,
                    system: draft.system,
                    attachments: Vec::new(),
                });
            }
        }
    }

    pub(super) fn prune_deleted_drafts(&mut self) {
        let history = &self.history;
        self.drafts
            .retain(|draft| !list(history).iter().any(|item| item["id"] == draft.id && item["deleted"] == true));
    }

    pub(super) fn durable_drafts(&self, model: &str) -> Vec<super::drafts::Draft> {
        let mut drafts: Vec<_> = self
            .drafts
            .iter()
            .map(|draft| super::drafts::Draft {
                id: draft.id.clone(),
                model: draft.model.clone(),
                input: draft.input.clone(),
                system: draft.system.clone(),
            })
            .collect();
        let saved_system = list(&self.history)
            .iter()
            .find(|item| item["id"] == self.id)
            .map(|item| txt(&item["system"]))
            .unwrap_or_default();
        if !self.input.is_empty() || self.system != saved_system {
            drafts.retain(|draft| draft.id != self.id);
            drafts.push(super::drafts::Draft {
                id: self.id.clone(),
                model: model.to_owned(),
                input: self.input.clone(),
                system: self.system.clone(),
            });
        }
        drafts
    }

    fn add_files(&mut self, paths: Vec<PathBuf>) -> anyhow::Result<()> {
        let mut combined = self.attachments.clone();
        for path in paths {
            if !combined.contains(&path) {
                combined.push(path);
            }
        }
        validate_attachments(&combined)?;
        for path in &combined {
            attachment(path)?;
        }
        for path in &combined {
            if !durable_recent(path) || self.clipboard_files.iter().any(|file| file.path() == path) {
                continue;
            }
            self.recent_files.retain(|item| item != path);
            self.recent_files.insert(0, path.clone());
        }
        self.recent_files.truncate(12);
        if self.attachments != combined {
            self.attachment_revision = self.attachment_revision.wrapping_add(1);
            self.attachments = combined;
        }
        Ok(())
    }
    pub(super) fn generation(&mut self, model: &str) -> &mut Generation {
        self.generation.entry(model.to_owned()).or_default()
    }

    pub(super) fn can_export(&self) -> bool {
        !self.messages.is_empty()
    }

    pub(super) fn export_markdown(&self) -> String {
        let mut output = String::from("# RaptorLLM conversation\n\n");
        if !self.system.is_empty() {
            output.push_str("## System instructions\n\n");
            output.push_str(&self.system);
            output.push_str("\n\n");
        }
        for message in &self.messages {
            let role = match txt(&message["role"]) {
                "user" => "User",
                "assistant" => "Assistant",
                _ => "Message",
            };
            output.push_str(&format!("## {role}\n\n"));
            if let Some(model) = message["model"].as_str().filter(|model| !model.is_empty()) {
                output.push_str(&format!("Model: {model}\n\n"));
            }
            if let Some(parts) = message["content"].as_array() {
                for part in parts {
                    if let Some(text) = part["text"].as_str() {
                        output.push_str(text);
                        output.push_str("\n\n");
                    } else {
                        output.push_str("[Attachment omitted from text export]\n\n");
                    }
                }
            } else {
                output.push_str(text(message));
                output.push_str("\n\n");
            }
            if let Some(reasoning) = message["reasoning"].as_str().filter(|text| !text.is_empty()) {
                output.push_str("### Reasoning\n\n");
                output.push_str(reasoning);
                output.push_str("\n\n");
            }
        }
        output
    }

    pub(super) fn id(&self) -> &str {
        &self.id
    }

    pub(super) fn last_usage(&self) -> Option<&Value> {
        self.messages.last()?.get("usage")
    }

    pub fn answer(&self) -> &str {
        self.messages.last().map(text).unwrap_or_default()
    }
    pub(super) fn has_partial_answer(&self) -> bool {
        self.messages
            .last()
            .is_some_and(|message| !text(message).is_empty() || !txt(&message["reasoning"]).is_empty())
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
            if let Some(last) = self.messages.last_mut() {
                last["usage"] = chunk["usage"].clone();
            }
        }
        if let Some(speed) = chunk["timings"]["predicted_per_second"].as_f64() {
            self.stats.push_str(&format!("  ·  {speed:.1} tok/s"));
        }
        if chunk["choices"][0]["finish_reason"] == "length" {
            self.stats.push_str("  ·  Token limit reached");
        }
    }
    pub fn failed(&mut self) -> bool {
        if !self.has_partial_answer() {
            self.sent_attachments = None;
            self.messages.pop();
            if !self.input.is_empty() {
                if let Some(user) = self.messages.last_mut() {
                    user["failed"] = json!(true);
                    return true;
                }
            }
            if let Some(user) = self.messages.pop() {
                self.input = text(&user).to_owned();
            }
        }
        false
    }
    fn reset(&mut self) {
        self.id = uuid::Uuid::new_v4().to_string();
        self.revision = 0;
        self.messages.clear();
        self.input.clear();
        self.stats.clear();
        self.attachments.clear();
        self.sent_attachments = None;
        self.system.clear();
        self.estimate = Value::Null;
    }
    fn leave(&mut self, model: &str) {
        let saved = list(&self.history).iter().find(|item| item["id"] == self.id);
        if !self.input.is_empty()
            || !self.attachments.is_empty()
            || self.system != saved.map(|item| txt(&item["system"])).unwrap_or_default()
        {
            self.drafts.push(Draft {
                id: self.id.clone(),
                model: model.to_owned(),
                input: std::mem::take(&mut self.input),
                system: std::mem::take(&mut self.system),
                attachments: std::mem::take(&mut self.attachments),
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
            self.attachments = draft.attachments;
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
        let settings = self.generation.get(model).cloned().unwrap_or_default();
        let mut messages = Vec::new();
        if !self.system.trim().is_empty() {
            messages.push(json!({"role":"system","content":self.system}));
        }
        messages.extend(self.messages.iter().map(|m| json!({"role":m["role"],"content":m["content"]})));
        let mut req = json!({"model":model,"messages":messages,"stream":true,"stream_options":{"include_usage":true},
            "temperature":settings.temperature,"top_p":settings.top_p,"protect_context":native.is_some()});
        for (key, value) in [
            ("top_k", json!(settings.top_k)),
            ("min_p", json!(settings.min_p)),
            ("repeat_penalty", json!(settings.repeat_penalty)),
            ("presence_penalty", json!(settings.presence_penalty)),
            ("frequency_penalty", json!(settings.frequency_penalty)),
            ("seed", json!(settings.seed)),
        ] {
            if !value.is_null() {
                req[key] = value;
            }
        }
        let stop: Vec<_> = settings.stop.lines().filter(|line| !line.is_empty()).collect();
        if !stop.is_empty() {
            req["stop"] = json!(stop);
        }
        if let Some(limit) = settings.limit {
            req["max_tokens"] = json!(limit);
        }
        if let Some(on) = settings.thinking {
            req["chat_template_kwargs"] = json!({"enable_thinking":on});
            if on {
                let (_, standard, qwen4) = EFFORTS[settings.effort.min(EFFORTS.len() - 1)];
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
    pub(super) fn chat_shortcuts(&mut self, ctx: &egui::Context) {
        if self.page != Page::Chat
            || !self.can_switch_chat()
            || self.workflows.is_active()
            || self.workflow_dispatch.is_some()
            || self.command_palette
        {
            return;
        }
        let modifiers = egui::Modifiers {
            command: true,
            shift: true,
            ..Default::default()
        };
        let keys = [egui::Key::E, egui::Key::R, egui::Key::G, egui::Key::C, egui::Key::D, egui::Key::B];
        let Some(key) = keys.iter().position(|&k| ctx.input_mut(|i| i.consume_key(modifiers, k))) else {
            return;
        };
        #[cfg(feature = "blood")]
        let index = {
            unsafe extern "C" {
                fn raptor_chat_shortcut(key: u32, roles: *const u8, n: usize) -> usize;
            }
            let rows = message_roles(&self.chat.messages);
            let index = raptor_blood::checked(unsafe { raptor_chat_shortcut(key as u32, rows.as_ptr(), rows.len()) });
            (index < rows.len()).then_some(index)
        };
        #[cfg(not(feature = "blood"))]
        let index = match key {
            0 => self.chat.messages.iter().rposition(|message| message["role"] == "user"),
            1..=3 => self.chat.messages.iter().rposition(|message| message["role"] == "assistant"),
            _ => self.chat.messages.len().checked_sub(1),
        };
        let action = index.map(
            [
                MessageAction::Edit,
                MessageAction::Retry,
                MessageAction::Regenerate,
                MessageAction::Continue,
                MessageAction::Delete,
                MessageAction::Branch,
            ][key],
        );
        if let Some(action) = action {
            self.message_action(action);
        }
    }

    fn message_action(&mut self, action: MessageAction) {
        if !self.can_switch_chat() || self.chat.revision == 0 || !self.chat.input.is_empty() || !self.chat.attachments.is_empty() {
            self.error = "Save the current chat and clear or send its draft before changing messages.".into();
            return;
        }
        self.chat.pending_action = Some(action);
    }

    fn message_action_dialog(&mut self, ctx: &egui::Context) {
        let Some(action) = self.chat.pending_action else { return };
        let mut choice = None;
        let modal = egui::Modal::new("message-action".into()).show(ctx, |ui| {
            ui.heading("Choose where to apply this action");
            ui.label("Creating a branch preserves this conversation. Changing this chat can remove or replace later messages.");
            ui.horizontal_wrapped(|ui| {
                if ui.button("Cancel").clicked() {
                    choice = Some(None);
                }
                if ui.button("Create branch").clicked() {
                    choice = Some(Some(true));
                }
                if !matches!(action, MessageAction::Branch(_)) && ui.button("Change this chat").clicked() {
                    choice = Some(Some(false));
                }
            });
        });
        if let Some(selection) = choice {
            self.chat.pending_action = None;
            if let Some(branch) = selection {
                self.execute_message_action(action, branch);
            }
        } else if modal.should_close() {
            self.chat.pending_action = None;
        }
    }

    fn execute_message_action(&mut self, action: MessageAction, branch: bool) {
        let (messages, input, send) = match prepare_message_action(&self.chat.messages, action) {
            Ok(prepared) => prepared,
            Err(error) => {
                self.error = error.into();
                return;
            }
        };
        if branch {
            self.chat.id = uuid::Uuid::new_v4().to_string();
            self.chat.revision = 0;
        }
        self.chat.messages = messages;
        self.chat.input = input.unwrap_or_default();
        self.chat.focus_draft = true;
        self.notice = if branch {
            "Created a new branch; the original chat is unchanged."
        } else {
            "Changed the current conversation."
        }
        .into();
        if send {
            self.submit();
        } else if self.chat.input.is_empty() {
            self.save_chat();
        }
    }

    pub(super) fn enqueue_prompt(&mut self, model: String, text: String) -> Result<(), String> {
        if model.is_empty() || text.trim().is_empty() {
            return Err("Select a model and enter a prompt.".into());
        }
        self.chat.prompts.push_back(QueuedPrompt {
            chat_id: self.chat.id.clone(),
            model,
            text,
        });
        Ok(())
    }

    pub(super) fn advance_prompt_queue(&mut self) {
        if !self.can_switch_chat()
            || self.busy(Job::Update)
            || !self.error.is_empty()
            || self.chat.stats == "Stopped"
            || !self.chat.input.is_empty()
            || !self.chat.attachments.is_empty()
        {
            return;
        }
        let Some(next) = self.chat.prompts.front() else { return };
        if next.chat_id != self.chat.id || next.model != self.selected {
            return;
        }
        let next = self.chat.prompts.pop_front().expect("front exists");
        self.chat.input = next.text;
        self.submit();
    }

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
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64;
        let mut user = json!({"role":"user","content":self.chat.input.trim(),"timestamp":now});
        if let Err(e) = validate_attachments(&self.chat.attachments) {
            self.error = e.to_string();
            return;
        }
        let mut parts = vec![json!({"type":"text","text":self.chat.input.trim()})];
        for path in &self.chat.attachments {
            match attachment(path) {
                Ok(part) => parts.push(part),
                Err(e) => {
                    self.error = format!("{}: {e}", path.display());
                    return;
                }
            }
        }
        if parts.len() > 1 {
            user["content"] = json!(parts);
            self.chat.sent_attachments = Some((self.chat.id.clone(), self.chat.attachment_revision));
        } else {
            self.chat.sent_attachments = None;
        }
        self.chat.messages.push(user);
        let req = self.chat.payload(&self.selected, self.native_model());
        self.chat
            .messages
            .push(json!({"role":"assistant","content":"","reasoning":"","model":self.selected,"timestamp":now}));
        self.chat.input.clear();
        self.chat.stats.clear();
        self.chat.estimate = Value::Null;
        self.request(Job::Chat, "POST", "chat/completions".into(), req, None);
    }
    pub fn save_chat(&mut self) {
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
        self.request(Job::Save, "PUT", format!("raptor/chats/{}", c.id), record, None);
    }
    pub(super) fn can_switch_chat(&self) -> bool {
        self.access(self.page, 0, 0).switch
    }

    pub(super) fn action_blocked_reason(&self) -> &'static str {
        if self.save_failed {
            "Retry saving the conversation first."
        } else if self.workflows.is_active() || self.workflow_dispatch.is_some() {
            "Wait for the workflow or benchmark to finish."
        } else if self.busy(Job::Chat) {
            "Wait for the reply to finish or stop it."
        } else if self.switch.is_some() {
            "Choose an option in the model switch dialog."
        } else {
            "Wait for the current operation to finish."
        }
    }

    pub(super) fn finish_history_open(&mut self, record: Value) {
        let Some(id) = self.chat.pending_history_open.take() else { return };
        if !record.is_null() {
            if record["id"] != id {
                self.error = "The saved chat did not match the requested draft.".into();
                return;
            }
            let mut history = list(&self.chat.history).to_vec();
            history.retain(|item| item["id"] != id);
            history.push(record.clone());
            self.chat.history = json!(history);
            if record["deleted"] == true {
                self.chat.prune_deleted_drafts();
                self.error = "This chat was deleted; its draft was not reopened.".into();
                return;
            }
        }
        self.page = Page::Chat;
        if let Some(model) = self.chat.open(&id, &self.selected) {
            if list(&self.status["models"]).iter().any(|m| m["id"] == model) {
                self.selected = model;
            }
        }
        self.chat.focus_draft = true;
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
                if list(&self.chat.history)
                    .iter()
                    .any(|item| item["id"] == id && item["deleted"] != true)
                {
                    self.chat.pending_history_open = Some(id);
                    self.finish_history_open(Value::Null);
                } else {
                    self.chat.pending_history_open = Some(id.clone());
                    self.get(Job::OpenChat, &format!("chats/{}", escape(&id)));
                }
            }
            if self.chat.history_has_more {
                if let Some(cursor) = self.chat.history_cursor.clone() {
                    if ui
                        .add_enabled(!self.busy(Job::History), egui::Button::new("Load older chats"))
                        .clicked()
                    {
                        self.get(Job::History, &format!("chats?before={}", escape(&cursor)));
                    }
                }
            }
        });
    }
    pub fn conversation(&mut self, ui: &mut Ui) {
        let running = self.busy(Job::Chat);
        let idle = self.can_switch_chat() && !self.busy(Job::Update) && !self.workflows.is_active() && self.workflow_dispatch.is_none();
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
                                        self.request(Job::Update, "DELETE", format!("raptor/chats/{}", self.chat.id), Value::Null, None);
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
        if idle {
            let dropped = ui.input(|i| i.raw.dropped_files.clone());
            if !dropped.is_empty() {
                let mut paths = Vec::new();
                for file in dropped {
                    if let Some(path) = file.path {
                        paths.push(path);
                    } else {
                        self.error = "Dropped content has no local file path; use Attach files instead.".into();
                    }
                }
                if let Err(err) = self.chat.add_files(paths) {
                    self.error = err.to_string();
                }
            }
        }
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
                if !self.chat.prompts.is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(format!("{} queued prompt(s), text only", self.chat.prompts.len()));
                        if ui.button("Clear queue").clicked() {
                            self.chat.prompts.clear();
                        }
                        if self.chat.stats == "Stopped" && ui.button("Resume queue").clicked() {
                            self.chat.stats.clear();
                        }
                    });
                }
                let mut remove = None;
                self.chat.thumbnails.retain(|path, _| self.chat.attachments.contains(path));
                ui.horizontal_wrapped(|ui| {
                    for (index, path) in self.chat.attachments.iter().enumerate() {
                        if let Some(texture) = self
                            .chat
                            .thumbnails
                            .entry(path.clone())
                            .or_insert_with(|| thumbnail(ui.ctx(), path))
                        {
                            ui.image((texture.id(), texture.size_vec2()));
                        }
                        let name = path.file_name().unwrap_or_default().to_string_lossy();
                        let bytes = std::fs::metadata(path).ok().map(|m| m.len());
                        ui.label(format!(
                            "{} · {}",
                            name,
                            bytes.map(|n| size(&json!(n))).unwrap_or_else(|| "unavailable".into())
                        ));
                        if ui.add_enabled(idle, egui::Button::new("Remove")).clicked() {
                            remove = Some(index);
                        }
                    }
                });
                if let Some(index) = remove {
                    let path = self.chat.attachments.remove(index);
                    self.chat.thumbnails.remove(&path);
                    self.chat.attachment_revision = self.chat.attachment_revision.wrapping_add(1);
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
                        idle || (running && !self.chat_stopping && self.workflow_dispatch.is_none()),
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
                        ui.label(if self.chat_stopping { "Stopping" } else { "Generating" });
                        if ui
                            .add_enabled(!self.chat_stopping, egui::Button::new("Stop"))
                            .on_disabled_hover_text("Cancellation has already been requested.")
                            .clicked()
                        {
                            self.stop_generation();
                        }
                        let can_queue = self.workflow_dispatch.is_none() && !self.selected.is_empty() && !self.chat.input.trim().is_empty();
                        let queue_reason = if self.workflow_dispatch.is_some() {
                            "Queueing is unavailable during a workflow or benchmark."
                        } else if self.selected.is_empty() {
                            "Select a model first."
                        } else {
                            "Enter a text prompt to queue."
                        };
                        if ui
                            .add_enabled(can_queue, egui::Button::new("Queue text"))
                            .on_disabled_hover_text(queue_reason)
                            .clicked()
                            || (submit && can_queue)
                        {
                            let text = std::mem::take(&mut self.chat.input);
                            if let Err(error) = self.enqueue_prompt(self.selected.clone(), text.clone()) {
                                self.chat.input = text;
                                self.error = error;
                            } else {
                                self.notice = "Text queued. Attachments are not included.".into();
                            }
                        }
                    } else {
                        let ready = idle && !self.selected.is_empty() && !self.chat.input.trim().is_empty();
                        if ui
                            .add_enabled(idle, egui::Button::new("Attach files"))
                            .on_disabled_hover_text(self.action_blocked_reason())
                            .clicked()
                        {
                            if let Some(paths) = rfd::FileDialog::new().pick_files() {
                                if let Err(err) = self.chat.add_files(paths) {
                                    self.error = err.to_string();
                                }
                            }
                        }
                        if ui.add_enabled(idle, egui::Button::new("Paste image")).clicked() {
                            match clipboard_png() {
                                Ok(file) => {
                                    let path = file.path().to_owned();
                                    match self.chat.add_files(vec![path.clone()]) {
                                        Ok(()) => {
                                            self.chat.recent_files.retain(|item| item != &path);
                                            self.chat.clipboard_files.push(file);
                                        }
                                        Err(err) => self.error = err.to_string(),
                                    }
                                }
                                Err(err) => self.error = format!("Cannot paste image: {err}"),
                            }
                        }
                        if ui.add_enabled(idle, egui::Button::new("Project folder")).clicked() {
                            if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                                let entries = std::fs::read_dir(&folder).and_then(|entries| {
                                    let mut files = Vec::new();
                                    for entry in entries {
                                        let entry = entry?;
                                        if entry.file_type()?.is_file() {
                                            files.push(entry.path());
                                        }
                                    }
                                    files.sort();
                                    Ok(files)
                                });
                                match entries {
                                    Ok(files) => {
                                        self.chat.project_files = files;
                                        self.chat.project_folder = Some(folder);
                                    }
                                    Err(e) => self.error = format!("Cannot read project folder: {e}"),
                                }
                            }
                        }
                        if let Some(folder) = self.chat.project_folder.clone() {
                            let files = self.chat.project_files.clone();
                            ui.menu_button("Project files", |ui| {
                                ui.label(folder.display().to_string());
                                ui.weak("Top-level files only. Select each file to include it in the next message.");
                                egui::ScrollArea::vertical().max_height(240.).show(ui, |ui| {
                                    for path in files {
                                        if ui.button(path.file_name().unwrap_or_default().to_string_lossy()).clicked() {
                                            if let Err(err) = self.chat.add_files(vec![path]) {
                                                self.error = err.to_string();
                                            }
                                            ui.close();
                                        }
                                    }
                                });
                            });
                        }
                        if !self.chat.recent_files.is_empty() {
                            let recent = self.chat.recent_files.clone();
                            ui.menu_button("Recent files", |ui| {
                                for path in recent {
                                    if ui.button(path.file_name().unwrap_or_default().to_string_lossy()).clicked() {
                                        if let Err(err) = self.chat.add_files(vec![path]) {
                                            self.error = err.to_string();
                                        }
                                        ui.close();
                                    }
                                }
                            });
                        }
                        let can_count = idle && !self.busy(Job::Estimate) && !self.busy(Job::Update);
                        if let Some(model) = self.native_model().filter(|_| self.chat.attachments.is_empty()) {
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
                                .on_disabled_hover_text(if !idle {
                                    self.action_blocked_reason()
                                } else if self.selected.is_empty() {
                                    "Select a model first."
                                } else {
                                    "Enter a message first."
                                })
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
            let mut action = None;
            egui::ScrollArea::vertical()
                .id_salt(&self.chat.id)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    ui.add_space(10.);
                    for (i, message) in self.chat.messages.iter().enumerate() {
                        let pending = running && i + 1 == self.chat.messages.len();
                        ui.push_id((&self.chat.id, i), |ui| message_bubble(ui, message, pending));
                        ui.add_enabled_ui(idle, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                if message["role"] == "user" && ui.small_button("Edit & resend").clicked() {
                                    action = Some(MessageAction::Edit(i));
                                }
                                if message["role"] == "assistant" {
                                    if ui.small_button("Retry").clicked() {
                                        action = Some(MessageAction::Retry(i));
                                    }
                                    if self.chat.messages.iter().rposition(|message| message["role"] == "assistant") == Some(i)
                                        && ui.small_button("Regenerate").clicked()
                                    {
                                        action = Some(MessageAction::Regenerate(i));
                                    }
                                    if ui.small_button("Continue").clicked() {
                                        action = Some(MessageAction::Continue(i));
                                    }
                                }
                                if ui.small_button("Delete").clicked() {
                                    action = Some(MessageAction::Delete(i));
                                }
                                if ui.small_button("Branch here").clicked() {
                                    action = Some(MessageAction::Branch(i));
                                }
                            });
                        });
                    }
                    ui.add_space(10.);
                });
            if let Some(action) = action {
                self.message_action(action);
            }
        }
        self.message_action_dialog(ui.ctx());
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
        ui.separator();
        ui.strong("Named presets");
        ui.horizontal_wrapped(|ui| {
            ui.text_edit_singleline(&mut self.chat.preset_name);
            if ui.button("Save preset").clicked() {
                let name = self.chat.preset_name.trim().to_owned();
                if name.is_empty() {
                    self.error = "Enter a preset name.".into();
                } else {
                    let generation = self.chat.generation(&self.selected).clone();
                    self.preferences.presets.insert(
                        name,
                        preferences::Preset {
                            system: self.chat.system.clone(),
                            generation,
                        },
                    );
                    self.notice = "Preset saved.".into();
                }
            }
        });
        let mut names: Vec<_> = self.preferences.presets.keys().cloned().collect();
        names.sort();
        for name in names {
            ui.horizontal(|ui| {
                if ui.button(format!("Apply {name}")).clicked() {
                    if let Some(preset) = self.preferences.presets.get(&name).cloned() {
                        self.chat.system = preset.system;
                        self.chat.generation.insert(self.selected.clone(), preset.generation);
                        self.notice = format!("Applied preset {name}.");
                    }
                }
                if ui.button(format!("Delete {name}")).clicked() {
                    self.preferences.presets.remove(&name);
                }
            });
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
        ui.collapsing("Advanced sampling", |ui| {
            optional_number(ui, "Top k", &mut settings.top_k, 40);
            optional_number(ui, "Min p", &mut settings.min_p, 0.0);
            optional_number(ui, "Repeat penalty", &mut settings.repeat_penalty, 1.0);
            optional_number(ui, "Presence penalty", &mut settings.presence_penalty, 0.0);
            optional_number(ui, "Frequency penalty", &mut settings.frequency_penalty, 0.0);
            optional_number(ui, "Seed", &mut settings.seed, 0);
            ui.label("Stop sequences, one per line");
            ui.text_edit_multiline(&mut settings.stop);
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
                ui.colored_label(MINT, EFFORTS[settings.effort.min(EFFORTS.len() - 1)].0);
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
                    ui.vertical_centered(|ui| {
                        if ui.button("Guided setup").clicked() {
                            self.start_setup();
                        }
                    });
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

fn optional_number<T: egui::emath::Numeric + Copy>(ui: &mut Ui, label: &str, value: &mut Option<T>, default: T) {
    ui.horizontal(|ui| {
        let mut enabled = value.is_some();
        if ui.checkbox(&mut enabled, label).changed() {
            *value = enabled.then_some(default);
        }
        if let Some(number) = value {
            ui.add(egui::DragValue::new(number));
        }
    });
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
                if message["failed"] == true {
                    ui.colored_label(Color32::LIGHT_YELLOW, "Generation failed or was stopped before a reply.");
                }
                if let Some(model) = message["model"].as_str().filter(|model| !model.is_empty()) {
                    ui.label(RichText::new(model).small().color(MINT));
                }
                if let Some(timestamp) = message["timestamp"].as_u64() {
                    ui.weak(format!("Time: {timestamp} ms since Unix epoch"));
                }
                if let Some(tokens) = message["usage"]["completion_tokens"].as_u64() {
                    ui.weak(format!("{} input · {tokens} output tokens", message["usage"]["prompt_tokens"]));
                }
                if !txt(&message["reasoning"]).is_empty() {
                    ui.collapsing("Reasoning", |ui| ui.label(txt(&message["reasoning"])));
                }
                if message["content"].is_array() {
                    ui.label(RichText::new("File attached").small().color(Color32::WHITE));
                }
                if body.is_empty() {
                    ui.label(if pending { "…" } else { "No message text" });
                } else {
                    markdown::show(ui, body);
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
    fn markdown_export_omits_attachment_payloads() {
        let chat = Chat {
            system: "Be clear".into(),
            messages: vec![
                json!({"role":"user","content":[{"type":"text","text":"Question"},
                    {"type":"file","file":{"file_data":"do-not-export"}}]}),
                json!({"role":"assistant","model":"local","content":"Answer"}),
            ],
            ..Default::default()
        };
        let exported = chat.export_markdown();
        assert!(exported.contains("Question") && exported.contains("Answer"));
        assert!(exported.contains("Attachment omitted"));
        assert!(!exported.contains("do-not-export"));
    }

    #[test]
    fn message_actions_preserve_original_and_reject_multipart_retry() {
        let source = vec![
            json!({"role":"user","content":"first"}),
            json!({"role":"assistant","content":"answer"}),
            json!({"role":"user","content":"second"}),
            json!({"role":"assistant","content":"reply"}),
        ];
        let (edit, input, send) = prepare_message_action(&source, MessageAction::Edit(2)).unwrap();
        assert_eq!(edit.len(), 2);
        assert_eq!(input.as_deref(), Some("second"));
        assert!(!send);
        let (retry, input, send) = prepare_message_action(&source, MessageAction::Retry(1)).unwrap();
        assert!(retry.is_empty() && send);
        assert_eq!(input.as_deref(), Some("first"));
        assert!(prepare_message_action(&source, MessageAction::Regenerate(1)).is_err());
        assert!(prepare_message_action(&source, MessageAction::Regenerate(3)).unwrap().2);
        assert_eq!(prepare_message_action(&source, MessageAction::Continue(1)).unwrap().0.len(), 2);
        assert_eq!(prepare_message_action(&source, MessageAction::Delete(1)).unwrap().0.len(), 3);
        assert_eq!(prepare_message_action(&source, MessageAction::Branch(1)).unwrap().0.len(), 2);
        let multipart = vec![
            json!({"role":"user","content":[{"type":"text","text":"a"}]}),
            json!({"role":"assistant","content":"b"}),
        ];
        assert!(prepare_message_action(&multipart, MessageAction::Edit(0)).is_err());
        assert!(prepare_message_action(&multipart, MessageAction::Retry(1)).is_err());
        assert_eq!(source.len(), 4);
    }

    #[test]
    fn durable_drafts_keep_chat_identity_and_exclude_attachments() {
        let mut chat = Chat {
            input: "one".into(),
            system: "instruction".into(),
            ..Default::default()
        };
        chat.attachments.push("private-path".into());
        let id = chat.id.clone();
        chat.leave("model-one");
        chat.input = "two".into();
        let saved = chat.durable_drafts("model-two");
        assert_eq!(saved.len(), 2);
        let serialized = serde_json::to_string(&saved).unwrap();
        assert!(!serialized.contains("private-path"));
        let mut restored = Chat::default();
        restored.restore_drafts(saved);
        assert_eq!(restored.open(&id, "other").as_deref(), Some("model-one"));
        assert_eq!(restored.input, "one");
        assert!(restored.attachments.is_empty());
        restored.leave("model-one");
        restored.history = json!([{"id":id,"deleted":true}]);
        restored.prune_deleted_drafts();
        assert!(!restored.durable_drafts("other").iter().any(|draft| draft.id == id));
    }

    #[test]
    fn history_pages_keep_unlisted_drafts_and_merge_without_duplicates() {
        let mut chat = Chat::default();
        chat.restore_drafts(vec![super::super::drafts::Draft {
            id: "older".into(),
            model: "model".into(),
            input: "draft".into(),
            system: String::new(),
        }]);
        chat.history_page(json!([{"id":"first","_history_cursor":"1-first"}]), false);
        assert!(chat.drafts.iter().any(|draft| draft.id == "older"));
        chat.history_page(json!([{"id":"first","title":"updated"},{"id":"older","title":"older"}]), true);
        assert_eq!(list(&chat.history).len(), 2);
        assert_eq!(chat.open("older", "model").as_deref(), Some("model"));
        assert_eq!(chat.input, "draft");
    }

    #[test]
    fn attachment_selection_limits_and_deduplicates() {
        let dir = std::env::temp_dir().join(format!("raptor-attachments-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let one = dir.join("one.txt");
        let two = dir.join("two.txt");
        std::fs::write(&one, b"one").unwrap();
        std::fs::write(&two, b"two").unwrap();
        let mut chat = Chat::default();
        chat.add_files(vec![one.clone(), two.clone(), one.clone()]).unwrap();
        assert_eq!(chat.attachments, vec![one.clone(), two.clone()]);
        assert_eq!(attachment(&one).unwrap()["file"]["filename"], "one.txt");
        assert!(chat.add_files(vec![dir.join("missing")]).is_err());
        let binary = dir.join("unsupported.bin");
        std::fs::write(&binary, [1, 0, 2]).unwrap();
        assert!(chat.add_files(vec![binary]).unwrap_err().to_string().contains("unsupported"));
        assert_eq!(chat.attachments, vec![one, two]);
        let excessive: Vec<PathBuf> = (0..=MAX_ATTACHMENTS).map(|i| dir.join(format!("{i}"))).collect();
        assert!(validate_attachments(&excessive).unwrap_err().to_string().contains("at most"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn save_only_clears_the_unchanged_sent_selection() {
        let mut chat = Chat::default();
        chat.attachments.push("first.txt".into());
        let id = chat.id.clone();
        chat.sent_attachments = Some((id.clone(), chat.attachment_revision));
        chat.saved_attachments("different-chat");
        assert_eq!(chat.attachments.len(), 1);
        chat.attachment_revision += 1;
        chat.attachments.push("later.txt".into());
        chat.saved_attachments(&id);
        assert_eq!(chat.attachments.len(), 2);
        chat.sent_attachments = Some((id.clone(), chat.attachment_revision));
        chat.saved_attachments(&id);
        assert!(chat.attachments.is_empty());
    }

    #[test]
    fn switching_between_new_and_saved_chats_restores_each_draft() {
        let mut chat = Chat {
            input: "first draft".into(),
            attachments: vec!["example.txt".into()],
            system: "Be concise".into(),
            history: json!([{"id":"saved","revision":1,"title":"Plan","model":"two","messages":[{"role":"assistant","content":"Hello"}]}]),
            ..Default::default()
        };
        let first = chat.id.clone();
        assert_eq!(chat.open("saved", "one").as_deref(), Some("two"));
        assert!(chat.input.is_empty() && chat.attachments.is_empty());
        assert_eq!(chat.title(), "Plan");
        chat.input = "follow-up".into();
        chat.leave("two");
        assert_eq!(chat.open(&first, "two").as_deref(), Some("one"));
        assert_eq!(chat.input, "first draft");
        assert_eq!(chat.system, "Be concise");
        assert_eq!(chat.attachments, vec![PathBuf::from("example.txt")]);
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
    fn reasoning_only_partial_reply_is_not_discarded() {
        let mut chat = Chat {
            messages: vec![
                json!({"role":"user","content":"question"}),
                json!({"role":"assistant","content":"","reasoning":"partial reasoning"}),
            ],
            ..Default::default()
        };
        assert!(chat.has_partial_answer());
        chat.failed();
        assert_eq!(chat.messages.len(), 2);
        assert_eq!(chat.messages[1]["reasoning"], "partial reasoning");
    }

    #[test]
    fn advanced_settings_are_per_model_and_sent_only_when_set() {
        let mut chat = Chat::default();
        let settings = chat.generation("one");
        settings.top_k = Some(8);
        settings.min_p = Some(0.1);
        settings.seed = Some(42);
        settings.stop = "first\nsecond".into();
        let request = chat.payload("one", None);
        assert_eq!(request["top_k"], 8);
        assert_eq!(request["seed"], 42);
        assert_eq!(request["stop"], json!(["first", "second"]));
        assert!(chat.payload("other", None).get("top_k").is_none());
        let benchmark = Generation::benchmark();
        assert_eq!(benchmark.temperature, 0.0);
        assert_eq!(benchmark.limit, Some(96));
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

    #[test]
    fn failed_turn_preserves_a_newer_draft_and_original_multipart_message() {
        let original = json!({"role":"user","content":[
            {"type":"text","text":"earlier"},
            {"type":"file","file":{"filename":"example.txt"}}
        ]});
        let mut chat = Chat {
            input: "newer draft".into(),
            messages: vec![original.clone(), json!({"role":"assistant","content":""})],
            ..Default::default()
        };
        assert!(chat.failed());
        assert_eq!(chat.input, "newer draft");
        assert_eq!(chat.messages.len(), 1);
        assert_eq!(chat.messages[0]["content"], original["content"]);
        assert_eq!(chat.messages[0]["failed"], true);
    }
}
