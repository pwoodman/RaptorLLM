use super::*;
use raptor_server::{LoadChoice, LoadConflict};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Intent {
    Select,
    Load,
    Send,
}

pub(super) struct Switch {
    pub model: String,
    pub intent: Intent,
    pub conflict: LoadConflict,
    panel: Panel,
}

#[derive(serde::Deserialize)]
struct Panel {
    width: u32,
    heading: String,
    advice: String,
    warning: bool,
    keep: String,
    replace: String,
    together: String,
}

impl Panel {
    #[cfg(feature = "blood")]
    fn new(conflict: &LoadConflict) -> Self {
        unsafe extern "C" {
            fn raptor_switch_panel(count: usize, known: bool, need: u64, free: u64, out: *mut u8, len: usize) -> usize;
        }
        let mut out = [0; 1024];
        let estimate = conflict.required.zip(conflict.available);
        let (need, free) = estimate.unwrap_or_default();
        let size = raptor_blood::checked(unsafe {
            raptor_switch_panel(
                conflict.residents.len(),
                estimate.is_some(),
                need,
                free,
                out.as_mut_ptr(),
                out.len(),
            )
        });
        serde_json::from_slice(&out[..size]).expect("Blood model switch dialog")
    }

    #[cfg(not(feature = "blood"))]
    fn new(conflict: &LoadConflict) -> Self {
        let known = conflict.required.zip(conflict.available).is_some();
        let fits = conflict.can_share();
        Self {
            width: 445,
            heading: if fits {
                "Keep models loaded side by side?"
            } else {
                "Choose which model to keep"
            }
            .into(),
            advice: match (known, fits) {
                (false, _) => "VRAM fit could not be verified. Keep the current selection or switch.",
                (_, true) => "Models stay in VRAM. Replies run one at a time.",
                _ => "Not enough VRAM. Unload the current selection to switch.",
            }
            .into(),
            warning: known && !fits,
            keep: "Keep current".into(),
            replace: if conflict.residents.len() == 1 {
                "Unload & switch"
            } else {
                "Unload all & switch"
            }
            .into(),
            together: if fits { "Run side by side" } else { "" }.into(),
        }
    }
}

#[test]
fn dialog_buttons_require_confirmed_capacity() {
    let mut c = LoadConflict {
        residents: vec!["A".into()],
        required: None,
        available: Some(30),
    };
    let unknown = Panel::new(&c);
    assert!(unknown.together.is_empty() && !unknown.warning);
    c.required = Some(30);
    assert!(!Panel::new(&c).together.is_empty());
    c.required = Some(31);
    c.residents.push("B".into());
    let full = Panel::new(&c);
    assert!(full.warning && full.together.is_empty());
    assert_ne!(unknown.replace, full.replace);
}

impl Desktop {
    pub(super) fn choose_model(&mut self, model: String, intent: Intent) {
        if self.can_switch_chat() && !self.busy(Job::Update) {
            self.prepare(model, intent, None);
        }
    }

    fn prepare(&mut self, model: String, intent: Intent, decision: Option<(LoadChoice, Vec<String>)>) {
        self.error.clear();
        self.notice.clear();
        let (state, send, ctx) = (self.state.clone(), self.send.clone(), self.ctx.clone());
        let task = tokio::spawn(async move {
            let result = state.prepare_desktop_model(&model, intent == Intent::Select, decision).await;
            let _ = send.send(Event::Prepared(model, intent, result));
            ctx.request_repaint();
        });
        self.jobs.push((Job::Prepare, task));
    }

    pub(super) fn prepared(&mut self, model: String, intent: Intent, result: Result<Option<LoadConflict>, String>) {
        self.jobs.retain(|(job, _)| *job != Job::Prepare);
        self.next_poll = Instant::now();
        match result {
            Err(error) => {
                if self.workflow_dispatch.is_some() {
                    self.finish_isolated_prompt(Err(error.clone()));
                }
                self.error = error;
            }
            Ok(Some(conflict)) => {
                self.switch = Some(Switch {
                    model,
                    intent,
                    panel: Panel::new(&conflict),
                    conflict,
                })
            }
            Ok(None) => match intent {
                Intent::Select => {
                    self.selected = model;
                    self.chat.estimate = Value::Null;
                    self.page = Page::Chat;
                    self.chat.focus_draft = true;
                }
                Intent::Load => self.notice = format!("Loaded {model}"),
                Intent::Send => {
                    if self.selected == model {
                        self.send_ready();
                    } else {
                        if self.workflow_dispatch.is_some() {
                            self.finish_isolated_prompt(Err("The selected model changed.".into()));
                        }
                        self.error = "The selected model changed. Review your draft and send again.".into();
                    }
                }
            },
        }
    }

    pub(super) fn switch_dialog(&mut self, ctx: &egui::Context) {
        let Some(pending) = &self.switch else { return };
        let conflict = &pending.conflict;
        let panel = &pending.panel;
        let mut choice = None;
        let mut cancel = false;
        let modal = egui::Modal::new("model-switch".into()).show(ctx, |ui| {
            ui.set_width(panel.width as f32);
            ui.heading(panel.heading.as_str());
            ui.add_space(8.);
            ui.weak("Currently loaded");
            for id in &conflict.residents {
                ui.colored_label(MINT, id);
            }
            ui.add_space(6.);
            ui.weak("Requested");
            ui.strong(&pending.model);
            ui.separator();
            if let (Some(need), Some(free)) = (conflict.required, conflict.available) {
                ui.label(format!(
                    "Estimated VRAM needed: {}   ·   Available: {}",
                    size(&json!(need)),
                    size(&json!(free))
                ));
            }
            if panel.warning {
                ui.colored_label(Color32::LIGHT_YELLOW, panel.advice.as_str());
            } else {
                ui.weak(panel.advice.as_str());
            }
            ui.add_space(10.);
            ui.horizontal_wrapped(|ui| {
                if ui.button(panel.keep.as_str()).clicked() {
                    cancel = true;
                }
                if ui.add(super::ui::primary(panel.replace.as_str())).clicked() {
                    choice = Some(LoadChoice::Replace);
                }
                if !panel.together.is_empty() && ui.button(panel.together.as_str()).clicked() {
                    choice = Some(LoadChoice::Together);
                }
            });
        });
        if let Some(choice) = choice {
            let Switch {
                model, intent, conflict, ..
            } = self.switch.take().unwrap();
            self.prepare(model, intent, Some((choice, conflict.residents)));
        } else if cancel || modal.should_close() {
            self.switch = None;
            if self.workflow_dispatch.is_some() {
                self.finish_isolated_prompt(Err("Model switch cancelled.".into()));
            }
        }
    }
}
