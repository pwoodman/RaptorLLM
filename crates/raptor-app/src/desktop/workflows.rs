use eframe::egui;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Step {
    pub model: String,
    pub prompt: String,
    pub input: Input,
    pub transform: Transform,
}

#[derive(Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(super) enum Input {
    #[default]
    None,
    Previous,
}

#[derive(Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(super) enum Transform {
    #[default]
    AsIs,
    Trim,
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Workflow {
    pub name: String,
    pub steps: Vec<Step>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ResultEntry {
    pub step: usize,
    pub model: String,
    pub prompt: String,
    pub result: Result<String, String>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Run {
    pub id: String,
    pub name: String,
    pub steps: Vec<Step>,
    pub results: Vec<ResultEntry>,
    pub finished: bool,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Data {
    version: u32,
    workflows: Vec<Workflow>,
    runs: Vec<Run>,
}

pub(super) struct Submission {
    pub run_id: String,
    pub step_index: usize,
    pub model: String,
    pub prompt: String,
}

pub(super) struct Workflows {
    path: PathBuf,
    lock: Option<std::fs::File>,
    data: Data,
    pub error: String,
    editor: Workflow,
    compare_models: String,
    compare_prompt: String,
    active: Option<String>,
    in_flight: Option<(String, usize, String)>,
}

impl Workflows {
    pub fn unavailable() -> Self {
        Self {
            path: PathBuf::new(),
            lock: None,
            data: Data::default(),
            error: "Workflows are unavailable because the application state directory could not be found. No workflow data will be saved."
                .into(),
            editor: Workflow::default(),
            compare_models: String::new(),
            compare_prompt: String::new(),
            active: None,
            in_flight: None,
        }
    }

    pub fn open(directory: PathBuf) -> Self {
        let path = directory.join("workflows.json");
        let lock = std::fs::create_dir_all(&directory).and_then(|_| {
            let file = std::fs::File::options()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(directory.join("workflows.lock"))?;
            file.try_lock().map_err(std::io::Error::other)?;
            Ok::<_, std::io::Error>(file)
        });
        let (mut data, mut error) = match std::fs::read(&path) {
            Ok(bytes) => match serde_json::from_slice::<Data>(&bytes) {
                Ok(data) if data.version == 1 => (data, String::new()),
                Ok(_) => (Data::default(), "Unsupported workflows file version; it was left unchanged.".into()),
                Err(e) => (Data::default(), format!("Cannot read workflows; the file was left unchanged: {e}")),
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (
                Data {
                    version: 1,
                    ..Data::default()
                },
                String::new(),
            ),
            Err(e) => (Data::default(), format!("Cannot read workflows; the file was left unchanged: {e}")),
        };
        let lock = match lock {
            Ok(file) => Some(file),
            Err(e) => {
                data.version = 0;
                error = format!("Cannot lock workflows storage; the existing file was left unchanged: {e}");
                None
            }
        };
        Self {
            path,
            lock,
            data,
            error,
            editor: Workflow::default(),
            compare_models: String::new(),
            compare_prompt: String::new(),
            active: None,
            in_flight: None,
        }
    }

    fn save(&mut self) -> Result<(), String> {
        if self.data.version != 1 || self.lock.is_none() {
            return Err("Workflows storage is unavailable; the existing file was not changed.".into());
        }
        let parent = self.path.parent().ok_or("Invalid workflows directory")?;
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        let mut file = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
        serde_json::to_writer(&mut file, &self.data).map_err(|e| e.to_string())?;
        file.as_file().sync_all().map_err(|e| e.to_string())?;
        file.persist(&self.path).map_err(|e| e.to_string())?;
        Ok(())
    }

    fn record(&mut self) {
        if let Err(error) = self.save() {
            self.error = format!("Could not save workflows: {error}");
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }

    fn start(&mut self, workflow: Workflow) -> Result<(), String> {
        if self.is_active() {
            return Err("A workflow is already running.".into());
        }
        if self.data.version != 1 || self.lock.is_none() {
            return Err("Workflows storage is unavailable; no run was started.".into());
        }
        if workflow.steps.is_empty()
            || workflow
                .steps
                .iter()
                .any(|s| s.model.trim().is_empty() || s.prompt.trim().is_empty())
        {
            return Err("Every step needs a model and prompt.".into());
        }
        if workflow.steps[0].input == Input::Previous {
            return Err("The first step has no previous output.".into());
        }
        let run = Run {
            id: uuid::Uuid::new_v4().to_string(),
            name: workflow.name,
            steps: workflow.steps,
            results: Vec::new(),
            finished: false,
        };
        self.active = Some(run.id.clone());
        self.data.runs.push(run);
        if let Err(error) = self.save() {
            self.data.runs.pop();
            self.active = None;
            return Err(format!("Could not save the run: {error}"));
        }
        Ok(())
    }

    pub fn next_submission(&mut self) -> Option<Submission> {
        if self.in_flight.is_some() {
            return None;
        }
        let id = self.active.as_ref()?;
        let run = self.data.runs.iter().find(|run| &run.id == id)?;
        let index = run.results.len();
        let step = run.steps.get(index)?;
        let mut prompt = step.prompt.clone();
        if step.input == Input::Previous {
            let previous = run.results.last()?.result.as_ref().ok()?;
            let input = match step.transform {
                Transform::AsIs => previous.as_str(),
                Transform::Trim => previous.trim(),
            };
            prompt.push_str("\n\n");
            prompt.push_str(input);
        }
        let submission = Submission {
            run_id: id.clone(),
            step_index: index,
            model: step.model.clone(),
            prompt,
        };
        self.in_flight = Some((id.clone(), index, submission.prompt.clone()));
        Some(submission)
    }

    pub fn complete(&mut self, run_id: &str, step_index: usize, result: Result<String, String>) {
        if self
            .in_flight
            .as_ref()
            .is_none_or(|(id, index, _)| id != run_id || *index != step_index)
        {
            return;
        }
        let (_, _, prompt) = self.in_flight.take().expect("matching submission");
        let Some(run) = self.data.runs.iter_mut().find(|run| run.id == run_id) else {
            return;
        };
        let Some(step) = run.steps.get(step_index) else { return };
        let failed = result.is_err();
        run.results.push(ResultEntry {
            step: step_index,
            model: step.model.clone(),
            prompt,
            result,
        });
        if failed || run.results.len() == run.steps.len() {
            run.finished = true;
            self.active = None;
        }
        if let Err(error) = self.save() {
            self.active = None;
            self.error = format!("Could not save the result; the remaining steps were stopped: {error}");
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Workflows and model comparison");
        ui.label("Runs use the normal chat and model-switch controls. Prompts and results stay on this device.");
        if !self.error.is_empty() {
            ui.colored_label(egui::Color32::LIGHT_RED, &self.error);
        }
        ui.separator();
        ui.heading("Compare models");
        ui.label("Model IDs, one per line");
        ui.text_edit_multiline(&mut self.compare_models);
        ui.label("Prompt");
        ui.text_edit_multiline(&mut self.compare_prompt);
        if ui.add_enabled(!self.is_active(), egui::Button::new("Run comparison")).clicked() {
            let steps: Vec<_> = self
                .compare_models
                .lines()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|model| Step {
                    model: model.into(),
                    prompt: self.compare_prompt.clone(),
                    ..Step::default()
                })
                .collect();
            if steps.len() < 2 {
                self.error = "Choose at least two models to compare.".into();
            } else if let Err(e) = self.start(Workflow {
                name: "Model comparison".into(),
                steps,
            }) {
                self.error = e;
            }
        }
        ui.separator();
        ui.heading("Workflow editor");
        ui.horizontal(|ui| {
            ui.label("Name");
            ui.text_edit_singleline(&mut self.editor.name);
        });
        let mut remove = None;
        for (index, step) in self.editor.steps.iter_mut().enumerate() {
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!("Step {}", index + 1));
                    if ui.button("Remove").clicked() {
                        remove = Some(index);
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Model ID");
                    ui.text_edit_singleline(&mut step.model);
                });
                ui.label("Prompt");
                ui.text_edit_multiline(&mut step.prompt);
                ui.horizontal(|ui| {
                    ui.label("Input");
                    ui.selectable_value(&mut step.input, Input::None, "None");
                    ui.selectable_value(&mut step.input, Input::Previous, "Previous output");
                    if step.input == Input::Previous {
                        ui.selectable_value(&mut step.transform, Transform::AsIs, "As is");
                        ui.selectable_value(&mut step.transform, Transform::Trim, "Trim");
                    }
                });
            });
        }
        if let Some(index) = remove {
            self.editor.steps.remove(index);
        }
        ui.horizontal(|ui| {
            if ui.button("Add step").clicked() {
                self.editor.steps.push(Step::default());
            }
            if ui.button("Save workflow").clicked() {
                if self.editor.name.trim().is_empty() {
                    self.error = "Name the workflow first.".into();
                } else {
                    self.data.workflows.push(self.editor.clone());
                    self.record();
                }
            }
            if ui.add_enabled(!self.is_active(), egui::Button::new("Run workflow")).clicked() {
                if let Err(e) = self.start(self.editor.clone()) {
                    self.error = e;
                }
            }
        });
        ui.separator();
        ui.heading("Saved workflows");
        let mut load = None;
        for (index, workflow) in self.data.workflows.iter().enumerate() {
            if ui.button(&workflow.name).clicked() {
                load = Some(index);
            }
        }
        if let Some(index) = load {
            self.editor = self.data.workflows[index].clone();
        }
        ui.separator();
        ui.heading("Runs");
        for run in self.data.runs.iter().rev() {
            ui.group(|ui| {
                ui.strong(format!("{} · {}", run.name, if run.finished { "finished" } else { "incomplete" }));
                ui.columns(run.results.len().max(1), |columns| {
                    for (column, result) in columns.iter_mut().zip(&run.results) {
                        column.strong(format!("{} · step {}", result.model, result.step + 1));
                        match &result.result {
                            Ok(text) => {
                                column.label(text);
                            }
                            Err(error) => {
                                column.colored_label(egui::Color32::LIGHT_RED, error);
                            }
                        }
                    }
                });
                if ui.button("Export this run…").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .set_file_name(&super::interface::layout().dialogs[1])
                        .save_file()
                    {
                        match serde_json::to_vec_pretty(run).map_err(|e| e.to_string()).and_then(|data| {
                            use std::io::Write;
                            let mut file = std::fs::OpenOptions::new()
                                .write(true)
                                .create_new(true)
                                .open(path)
                                .map_err(|e| e.to_string())?;
                            file.write_all(&data).map_err(|e| e.to_string())
                        }) {
                            Ok(()) => {}
                            Err(e) => self.error = format!("Could not export run: {e}"),
                        }
                    }
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(model: &str, prompt: &str, input: Input) -> Step {
        Step {
            model: model.into(),
            prompt: prompt.into(),
            input,
            transform: Transform::Trim,
        }
    }

    #[test]
    fn workflow_chains_only_completed_output_and_rejects_stale_callbacks() {
        let dir = tempfile::tempdir().unwrap();
        let mut flows = Workflows::open(dir.path().into());
        flows
            .start(Workflow {
                name: "chain".into(),
                steps: vec![step("a", "one", Input::None), step("b", "two", Input::Previous)],
            })
            .unwrap();
        let first = flows.next_submission().unwrap();
        assert!(flows.next_submission().is_none());
        flows.complete(&first.run_id, 1, Ok("wrong".into()));
        assert!(flows.next_submission().is_none());
        flows.complete(&first.run_id, 0, Ok("  output  ".into()));
        let second = flows.next_submission().unwrap();
        assert_eq!(second.prompt, "two\n\noutput");
        assert_eq!(second.model, "b");
        flows.complete(&second.run_id, 1, Err("cancelled".into()));
        assert!(!flows.is_active());
        assert!(flows.data.runs[0].finished);
        drop(flows);
        let reopened = Workflows::open(dir.path().into());
        assert_eq!(reopened.data.runs[0].results.len(), 2);
    }

    #[test]
    fn comparisons_are_independent_and_bad_files_are_preserved() {
        let dir = tempfile::tempdir().unwrap();
        let mut flows = Workflows::open(dir.path().into());
        flows
            .start(Workflow {
                name: "compare".into(),
                steps: vec![step("a", "same", Input::None), step("b", "same", Input::None)],
            })
            .unwrap();
        let first = flows.next_submission().unwrap();
        flows.complete(&first.run_id, 0, Ok("answer a".into()));
        let second = flows.next_submission().unwrap();
        assert_eq!(second.prompt, "same");
        flows.complete(&second.run_id, 1, Ok("answer b".into()));
        assert_eq!(flows.data.runs[0].results[1].model, "b");
        drop(flows);
        std::fs::write(dir.path().join("workflows.json"), b"invalid").unwrap();
        let mut damaged = Workflows::open(dir.path().into());
        assert!(damaged.save().is_err());
        assert_eq!(std::fs::read(dir.path().join("workflows.json")).unwrap(), b"invalid");
    }

    #[test]
    fn unavailable_storage_cannot_save_or_start() {
        let mut flows = Workflows::unavailable();
        assert!(!flows.error.is_empty());
        assert!(flows.path.as_os_str().is_empty());
        assert!(flows.save().is_err());
        assert!(flows
            .start(Workflow {
                name: "example".into(),
                steps: vec![step("model", "prompt", Input::None)],
            })
            .is_err());
        assert!(!flows.is_active());
    }

    #[test]
    fn incomplete_and_unknown_fields_cannot_be_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("workflows.json");
        for original in [
            r#"{"version":1}"#,
            r#"{"version":1,"workflows":[],"runs":[],"extra":"keep"}"#,
            r#"{"version":1,"workflows":[{"name":"saved","steps":[],"extra":true}],"runs":[]}"#,
            r#"{"version":2,"workflows":[],"runs":[]}"#,
        ] {
            std::fs::write(&path, original).unwrap();
            let mut flows = Workflows::open(dir.path().into());
            assert!(!flows.error.is_empty());
            assert!(flows.save().is_err());
            assert!(flows
                .start(Workflow {
                    name: "example".into(),
                    steps: vec![step("model", "prompt", Input::None)],
                })
                .is_err());
            drop(flows);
            assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        }
    }
}
