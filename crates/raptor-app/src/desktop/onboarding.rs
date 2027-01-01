use super::*;

#[derive(Default)]
pub(super) struct Onboarding {
    pub open: bool,
    pub data: Value,
    step: u8,
    task: usize,
}

fn task_score(pick: &Value, task: usize) -> u8 {
    let description = txt(&pick["about"]).to_lowercase();
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_setup_rank(task: usize, description: *const u8, n: usize, vision: bool) -> u8;
        }
        raptor_blood::checked(unsafe { raptor_setup_rank(task, description.as_ptr(), description.len(), pick["vision"] == true) })
    }
    #[cfg(not(feature = "blood"))]
    match task {
        1 => u8::from(description.contains("code")),
        2 => u8::from(description.contains("reasoning")),
        3 => u8::from(pick["vision"] == true),
        _ => 0,
    }
}

impl Desktop {
    pub(super) fn start_setup(&mut self) {
        self.onboarding.open = true;
        self.onboarding.step = 0;
        self.get(Job::Starter, "starter");
    }

    pub(super) fn setup_dialog(&mut self, ctx: &egui::Context) {
        if !self.onboarding.open || self.welcome_open {
            return;
        }
        let mut open = true;
        egui::Window::new("Get started")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(480.)
            .show(ctx, |ui| {
                match self.onboarding.step {
                    0 => {
                        ui.heading("1. Hardware");
                        if self.onboarding.data.is_null() {
                            ui.label("Detecting available hardware and model fit…");
                            if !self.busy(Job::Starter) && ui.button("Retry detection").clicked() {
                                self.get(Job::Starter, "starter");
                            }
                        } else {
                            let data = &self.onboarding.data;
                            ui.label(format!("GPU: {}", data["gpu"]["name"].as_str().unwrap_or("Not detected")));
                            ui.label(format!("System memory: {}", size(&data["ram_bytes"])));
                            ui.label(format!("Free download space: {}", size(&data["disk_free_bytes"])));
                            if ui.button("Next").clicked() {
                                self.onboarding.step = 1;
                            }
                        }
                    }
                    1 => {
                        ui.heading("2. Choose a task");
                        for (i, label) in super::interface::layout().tasks.iter().enumerate() {
                            ui.radio_value(&mut self.onboarding.task, i, label.as_str());
                        }
                        ui.weak("Recommendations use hardware fit and the catalog's task descriptions.");
                        if ui.button("See recommendations").clicked() {
                            self.onboarding.step = 2;
                        }
                    }
                    _ => {
                        ui.heading("3. Choose a model");
                        let mut picks = list(&self.onboarding.data["picks"]).to_vec();
                        picks.sort_by_key(|pick| std::cmp::Reverse(task_score(pick, self.onboarding.task)));
                        if self.onboarding.task == 3 {
                            picks.retain(|pick| pick["vision"] == true);
                        }
                        if picks.is_empty() {
                            ui.label("No suitable starter model was found. You can browse the Model Hub or add a model folder.");
                        }
                        egui::ScrollArea::vertical().max_height(290.).show(ui, |ui| {
                            for pick in picks {
                                ui.group(|ui| {
                                    ui.strong(txt(&pick["name"]));
                                    ui.label(txt(&pick["about"]));
                                    ui.label(format!(
                                        "Download: {} · Fit: {}",
                                        size(&pick["bytes"]),
                                        txt(&pick["fit"]["verdict"])
                                    ));
                                    if ui.button("Review files").clicked() {
                                        match self.review_starter(txt(&pick["repo"])) {
                                            Ok(()) => self.onboarding.open = false,
                                            Err(error) => self.error = error.into(),
                                        }
                                    }
                                });
                            }
                        });
                    }
                }
                if self.onboarding.step > 0 && ui.button("Back").clicked() {
                    self.onboarding.step -= 1;
                }
            });
        self.onboarding.open &= open;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_ranking_uses_catalog_capabilities() {
        let code = json!({"about":"Good at reasoning, code and tools.", "vision":false});
        let vision = json!({"about":"Everyday questions.", "vision":true});
        assert!(task_score(&code, 1) > task_score(&vision, 1));
        assert!(task_score(&code, 2) > task_score(&vision, 2));
        assert!(task_score(&vision, 3) > task_score(&code, 3));
    }
}
