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
            Ok(Some(conflict)) => self.switch = Some(Switch { model, intent, conflict }),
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
        let mut choice = None;
        let mut cancel = false;
        let modal = egui::Modal::new("model-switch".into()).show(ctx, |ui| {
            ui.set_width(445.);
            ui.heading(if conflict.can_share() {
                "Keep models loaded side by side?"
            } else {
                "Choose which model to keep"
            });
            ui.add_space(8.);
            ui.weak("Currently loaded");
            for id in &conflict.residents {
                ui.colored_label(MINT, id);
            }
            ui.add_space(6.);
            ui.weak("Requested");
            ui.strong(&pending.model);
            ui.separator();
            match (conflict.required, conflict.available) {
                (Some(need), Some(free)) => {
                    ui.label(format!(
                        "Estimated VRAM needed: {}   ·   Available: {}",
                        size(&json!(need)),
                        size(&json!(free))
                    ));
                    if !conflict.can_share() {
                        ui.colored_label(Color32::LIGHT_YELLOW, "Not enough VRAM. Unload the current selection to switch.");
                    } else {
                        ui.weak("Models stay in VRAM. Replies run one at a time.");
                    }
                }
                _ => {
                    ui.weak("VRAM fit could not be verified. Keep the current selection or switch.");
                }
            }
            ui.add_space(10.);
            ui.horizontal_wrapped(|ui| {
                if ui.button("Keep current").clicked() {
                    cancel = true;
                }
                if ui
                    .add(super::ui::primary(if conflict.residents.len() == 1 {
                        "Unload & switch"
                    } else {
                        "Unload all & switch"
                    }))
                    .clicked()
                {
                    choice = Some(LoadChoice::Replace);
                }
                if conflict.can_share() && ui.button("Run side by side").clicked() {
                    choice = Some(LoadChoice::Together);
                }
            });
        });
        if let Some(choice) = choice {
            let Switch { model, intent, conflict } = self.switch.take().unwrap();
            self.prepare(model, intent, Some((choice, conflict.residents)));
        } else if cancel || modal.should_close() {
            self.switch = None;
            if self.workflow_dispatch.is_some() {
                self.finish_isolated_prompt(Err("Model switch cancelled.".into()));
            }
        }
    }
}
