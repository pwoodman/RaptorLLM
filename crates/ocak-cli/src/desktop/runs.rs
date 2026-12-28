//! Compare only journal data. Never associate a past request with live device readings.
use super::*;

const PAGE: usize = 25;
const SOURCES: &[(&str, &str)] = &[
    ("drive", "Raptor Drive"),
    ("mtp", "Native MTP"),
    ("lookup", "Prompt lookup"),
    ("model", "Draft model"),
    ("dflash", "DFlash"),
    ("self_draft", "Self-draft"),
];
const SORT: &[(&str, &str)] = &[
    ("timestamp", "Newest first"),
    ("gen_speed", "Fastest decode"),
    ("prompt_speed", "Fastest prefill"),
];

#[derive(Default)]
pub struct History {
    rows: Vec<Value>,
    view: Vec<usize>,
    query: String,
    sort: usize,
    page: usize,
    pins: Vec<String>,
    comparing: bool,
}

fn reading(value: &Value) -> Option<f64> {
    value.as_f64().filter(|n| n.is_finite() && *n >= 0.)
}

fn display(value: Option<f64>, digits: usize) -> String {
    value.map(|n| format!("{n:.digits$}")).unwrap_or_else(|| "—".into())
}

fn delta(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    let change = (b? / a.filter(|n| *n > 0.)? - 1.) * 100.;
    change.is_finite().then_some(change)
}

/// Count accepted drafts only. Whole-step time includes misses, setup and recovery.
fn efficiency(c: &Value) -> (Option<f64>, Option<f64>) {
    let (Some(steps), Some(accepted), Some(proposed)) = (c["steps"].as_u64(), c["accepted"].as_u64(), c["proposed"].as_u64()) else {
        return (None, None);
    };
    if steps == 0 || proposed == 0 || accepted > proposed {
        return (None, None);
    }
    let per_ms = reading(&c["step_ms"]).filter(|n| *n > 0.).map(|n| accepted as f64 / n);
    (Some(accepted as f64 / steps as f64), per_ms)
}

fn warnings(a: &Value, b: &Value) -> Vec<&'static str> {
    let mut reasons = Vec::new();
    let differs = |keys: &[&str]| keys.iter().any(|&k| a[k] != b[k]);
    let unknown = |keys: &[&str]| keys.iter().any(|&k| a[k].is_null() || b[k].is_null());
    if [a, b]
        .iter()
        .any(|r| r["status"] != "success" || r["gen_tokens"].as_u64().unwrap_or_default() == 0)
    {
        reasons.push("Both runs must be successful generations.");
    }
    if a["choices"] != 1 || b["choices"] != 1 {
        reasons.push("Each run needs one recorded choice.");
    }
    if txt(&a["model"]).is_empty() || txt(&a["quant"]).is_empty() || differs(&["model", "quant"]) {
        reasons.push("Model or quantization differs or is unknown.");
    }
    if differs(&["source", "endpoint", "stream"]) {
        reasons.push("Request source, endpoint or streaming mode differs.");
    }
    if unknown(&["prompt_tokens", "cached_tokens"]) || differs(&["prompt_tokens", "cached_tokens", "gen_tokens"]) {
        reasons.push("Token counts or cache use differ or are unknown.");
    }
    if unknown(&["num_ctx"]) || differs(&["num_ctx", "max_tokens", "reasoning_effort", "reasoning_max_tokens"]) {
        reasons.push("Check the context, output limit and reasoning settings.");
    }
    if unknown(&["temperature"])
        || differs(&["temperature", "top_k", "top_p"])
        || (reading(&a["temperature"]).is_some_and(|t| t > 0.) && (unknown(&["seed", "top_k", "top_p"]) || differs(&["seed"])))
    {
        reasons.push("Sampling settings differ or are unknown.");
    }
    reasons
}

fn age(row: &Value) -> String {
    let Some(ms) = row["timestamp"].as_u64() else { return "—".into() };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let secs = now.saturating_sub(ms / 1000);
    match secs {
        0..=59 => "Just now".into(),
        60..=3599 => format!("{} min ago", secs / 60),
        3600..=86399 => format!("{} h ago", secs / 3600),
        _ => format!("{} d ago", secs / 86400),
    }
}

fn metrics(ui: &mut Ui, a: &Value, b: Option<&Value>) {
    let issues = b.map(|r| warnings(a, r)).unwrap_or_default();
    if !issues.is_empty() {
        ui.colored_label(Color32::from_rgb(255, 190, 119), format!("Changes hidden. {}", issues.join(" ")));
    }
    if b.is_some() {
        ui.weak("Prompts and hardware can differ. The journal cannot confirm speedup, memory use or output parity.");
    }
    let other = b.unwrap_or(&Value::Null);
    let mut has_drafts = false;
    egui::Grid::new(ui.id().with("measurements"))
        .striped(true)
        .min_col_width(74.)
        .spacing([18., 5.])
        .show(ui, |ui| {
            ui.strong("Metric");
            if b.is_some() {
                ui.colored_label(MINT, "A");
                ui.colored_label(LILAC, "B");
                ui.strong("B vs A");
            } else {
                ui.strong("Measured");
            }
            ui.end_row();
            let metric = |ui: &mut Ui, name: &str, left: Option<f64>, right: Option<f64>, digits: usize| {
                ui.label(name);
                ui.monospace(display(left, digits));
                if b.is_some() {
                    ui.monospace(display(right, digits));
                    let change = delta(left, right).filter(|_| issues.is_empty());
                    ui.monospace(change.map(|d| format!("{d:+.1}%")).unwrap_or_else(|| "—".into()));
                }
                ui.end_row();
            };
            for (key, label, digits) in [
                ("prompt_speed", "Prefill (tok/s)", 2),
                ("gen_speed", "Decode (tok/s)", 2),
                ("ttft_ms", "First token (ms)", 1),
                ("prompt_tokens", "Prompt tokens", 0),
                ("cached_tokens", "Cached tokens", 0),
                ("gen_tokens", "Generated tokens", 0),
            ] {
                metric(ui, label, reading(&a[key]), reading(&other[key]), digits);
            }
            for &(key, label) in SOURCES {
                let (x, y) = (&a["drafting"][key], &other["drafting"][key]);
                if [x, y].iter().all(|v| v["proposed"].as_u64().unwrap_or_default() == 0) {
                    continue;
                }
                has_drafts = true;
                ui.colored_label(MINT, RichText::new(label).strong());
                ui.end_row();
                let (x_step, x_ms) = efficiency(x);
                let (y_step, y_ms) = efficiency(y);
                metric(ui, "Accepted / step", x_step, y_step, 2);
                metric(ui, "AT/ms", x_ms, y_ms, 5);
                for (field, name, digits) in [
                    ("steps", "Verify steps", 0),
                    ("proposed", "Proposed drafts", 0),
                    ("accepted", "Accepted drafts", 0),
                    ("setup_ms", "Draft & setup (ms)", 2),
                    ("verify_ms", "Verification (ms)", 2),
                    ("step_ms", "Whole steps (ms)", 2),
                ] {
                    metric(ui, name, reading(&x[field]), reading(&y[field]), digits);
                }
            }
        });
    if has_drafts {
        ui.weak("AT/ms counts accepted drafts per millisecond of whole steps, including setup, verification and recovery.");
    } else {
        ui.weak("No draft proposals recorded.");
    }
    ui.weak("A dash indicates unavailable data or an undefined comparison.");
}

impl History {
    pub fn replace(&mut self, mut page: Value) {
        self.rows = page
            .get_mut("rows")
            .and_then(Value::as_array_mut)
            .map(std::mem::take)
            .unwrap_or_default();
        self.pins.retain(|id| self.rows.iter().any(|r| r["id"] == *id));
        self.comparing &= self.pins.len() == 2;
        self.rebuild();
    }

    // Sorting 25,000 journal entries on every repaint would stall the window.
    fn rebuild(&mut self) {
        let q = self.query.trim().to_lowercase();
        self.view = (0..self.rows.len())
            .filter(|&i| {
                q.is_empty()
                    || ["id", "model", "source", "status", "quant"]
                        .iter()
                        .any(|&key| txt(&self.rows[i][key]).to_lowercase().contains(&q))
            })
            .collect();
        let key = SORT[self.sort].0;
        let score = |i: usize| reading(&self.rows[i][key]).unwrap_or(-1.);
        self.view.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then_with(|| b.cmp(&a)));
        self.page = self.page.min(self.view.len().saturating_sub(1) / PAGE);
    }

    fn pin(&mut self, id: &str) {
        if let Some(i) = self.pins.iter().position(|k| k == id) {
            self.pins.remove(i);
        } else if !id.is_empty() && self.pins.len() < 2 {
            self.pins.push(id.into());
        }
        self.comparing = self.pins.len() == 2;
    }

    fn pair(&self) -> Option<[&Value; 2]> {
        let [a, b] = self.pins.as_slice() else { return None };
        let find = |id: &str| self.rows.iter().find(|r| r["id"] == id);
        Some([find(a)?, find(b)?])
    }

    pub fn show(&mut self, ui: &mut Ui, loading: bool) {
        ui.heading("Request history");
        if self.rows.is_empty() {
            ui.weak(if loading {
                "Loading saved runs…"
            } else {
                "Send a message or run inference with the CLI to see results here."
            });
            return;
        }
        ui.horizontal_wrapped(|ui| {
            let changed = ui
                .add(
                    egui::TextEdit::singleline(&mut self.query)
                        .hint_text("Search runs, models or sources")
                        .desired_width(240.),
                )
                .changed();
            let before = self.sort;
            egui::ComboBox::from_id_salt("run-order")
                .selected_text(SORT[self.sort].1)
                .show_ui(ui, |ui| {
                    for (i, &(_, label)) in SORT.iter().enumerate() {
                        ui.selectable_value(&mut self.sort, i, label);
                    }
                });
            if changed || before != self.sort {
                self.page = 0;
                self.rebuild();
            }
            ui.weak(format!("{} runs", self.view.len()));
        });
        ui.horizontal_wrapped(|ui| {
            match self.pins.len() {
                0 => {
                    ui.weak("Select two runs to compare.");
                }
                1 => {
                    ui.colored_label(MINT, "A selected · Choose run B");
                }
                _ => {
                    if ui.button("Compare A/B").clicked() {
                        self.comparing = true;
                    }
                }
            }
            if !self.pins.is_empty() && ui.button("Clear selection").clicked() {
                self.pins.clear();
                self.comparing = false;
            }
            if self.view.len() > PAGE {
                if ui.add_enabled(self.page > 0, egui::Button::new("Previous")).clicked() {
                    self.page -= 1;
                }
                let pages = self.view.len().div_ceil(PAGE);
                ui.label(format!("{} / {pages}", self.page + 1));
                if ui.add_enabled(self.page + 1 < pages, egui::Button::new("Next")).clicked() {
                    self.page += 1;
                }
            }
        });
        let mut clicked = None;
        for &i in self.view.iter().skip(self.page * PAGE).take(PAGE) {
            let row = &self.rows[i];
            let id = txt(&row["id"]);
            ui.push_id(id, |ui| {
                ui.separator();
                ui.horizontal(|ui| {
                    let at = self.pins.iter().position(|k| k == id);
                    let label = match at {
                        Some(0) => "A",
                        Some(_) => "B",
                        None => "+",
                    };
                    let action = egui::Button::new(label).min_size(egui::vec2(34., 30.)).selected(at.is_some());
                    if ui
                        .add_enabled(!id.is_empty() && (at.is_some() || self.pins.len() < 2), action)
                        .on_hover_text(if at.is_some() {
                            "Remove from comparison"
                        } else {
                            "Select for comparison"
                        })
                        .clicked()
                    {
                        clicked = Some(id.to_owned());
                    }
                    ui.vertical(|ui| {
                        ui.add(egui::Label::new(RichText::new(txt(&row["model"])).strong()).truncate())
                            .on_hover_text(txt(&row["model"]));
                        ui.weak(format!(
                            "{}  ·  {}  ·  {}  ·  {}",
                            age(row),
                            txt(&row["source"]),
                            txt(&row["status"]),
                            id.chars().take(8).collect::<String>()
                        ));
                        let summary = format!(
                            "{} prefill  /  {} decode tok/s",
                            display(reading(&row["prompt_speed"]), 1),
                            display(reading(&row["gen_speed"]), 1)
                        );
                        egui::CollapsingHeader::new(summary).id_salt("run-detail").show(ui, |ui| {
                            metrics(ui, row, None);
                            ui.collapsing("Recorded fields", |ui| {
                                ui.monospace(serde_json::to_string_pretty(row).unwrap());
                            });
                        });
                    });
                });
            });
        }
        if let Some(id) = clicked {
            self.pin(&id);
        }
        if self.comparing {
            self.dialog(ui.ctx());
        }
    }

    fn dialog(&mut self, ctx: &egui::Context) {
        let Some(pair) = self.pair() else { return };
        let mut swap = false;
        let modal = egui::Modal::new(egui::Id::new("compare-saved-runs")).show(ctx, |ui| {
            ui.set_width(630_f32.min(ctx.screen_rect().width() * 0.9));
            ui.horizontal(|ui| {
                ui.heading("Compare saved runs");
                swap = ui.button("Swap A/B").clicked();
                if ui.button("Close").clicked() {
                    ui.close();
                }
            });
            egui::ScrollArea::vertical()
                .max_height(ctx.screen_rect().height() * 0.74)
                .show(ui, |ui| {
                    ui.columns(2, |columns| {
                        for (i, row) in pair.iter().enumerate() {
                            let (letter, color) = if i == 0 { ("A", MINT) } else { ("B", LILAC) };
                            columns[i].colored_label(color, RichText::new(format!("{letter}  ·  {}", txt(&row["model"]))).strong());
                            columns[i].weak(format!(
                                "{}  ·  {}  ·  {}",
                                txt(&row["quant"]),
                                txt(&row["status"]),
                                txt(&row["source"])
                            ));
                            columns[i].weak(format!("{}  ·  {}", age(row), txt(&row["id"]).chars().take(8).collect::<String>()));
                        }
                    });
                    metrics(ui, pair[0], Some(pair[1]));
                });
        });
        if swap {
            self.pins.swap(0, 1);
        }
        if modal.should_close() {
            self.comparing = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace(i: usize) -> Value {
        json!({
            "id":format!("run-{i}"), "timestamp": i, "model":"fixture", "quant":"Q4",
            "source":"CLI", "endpoint":"run", "status":"success", "choices":1,
            "prompt_tokens":50, "gen_tokens":10, "cached_tokens":0,
            "prompt_speed":100, "gen_speed":40+i, "num_ctx":4096,
            "temperature":0.5, "top_k":40, "top_p":0.9, "seed":"789", "max_tokens":10,
            "drafting":{"mtp":{"steps":10, "proposed":15, "accepted":8, "step_ms":400, "setup_ms":50, "verify_ms":100}}
        })
    }

    #[test]
    fn accepted_drafts_use_whole_steps_and_preserve_missing_values() {
        let mut counters = trace(0)["drafting"]["mtp"].clone();
        assert_eq!(efficiency(&counters), (Some(0.8), Some(0.02)));
        counters["accepted"] = json!(0);
        assert_eq!(efficiency(&counters), (Some(0.), Some(0.)));
        counters["step_ms"] = json!(0);
        assert_eq!(efficiency(&counters), (Some(0.), None));
        counters["steps"] = json!(0);
        assert_eq!(efficiency(&counters), (None, None));
        assert_eq!(efficiency(&Value::Null), (None, None));
        assert_eq!(display(reading(&Value::Null), 2), "—");
        assert_eq!(delta(Some(0.), Some(3.)), None);
        assert_eq!(delta(Some(40.), Some(50.)), Some(25.));
        assert_eq!(delta(Some(40.), Some(30.)), Some(-25.));
    }

    #[test]
    fn hide_deltas_for_unknown_or_incompatible_measurements() {
        let a = trace(0);
        assert!(warnings(&a, &trace(1)).is_empty());
        for (key, value) in [
            ("status", json!("error")),
            ("status", json!("cancelled")),
            ("choices", json!(2)),
            ("choices", Value::Null),
            ("model", json!("other")),
            ("quant", json!("Q8")),
            ("num_ctx", json!(2048)),
            ("seed", json!("987")),
            ("top_p", Value::Null),
            ("temperature", json!(1.0)),
            ("prompt_tokens", json!(67)),
            ("gen_tokens", json!(0)),
            ("cached_tokens", json!(10)),
            ("cached_tokens", Value::Null),
        ] {
            let mut b = trace(1);
            b[key] = value;
            assert!(!warnings(&a, &b).is_empty(), "{key}");
        }
    }

    #[test]
    fn comparison_uses_saved_ids_across_paging_sorting_search_and_expiry() {
        let mut history = History::default();
        let mut rows: Vec<_> = (0..PAGE + 1).map(trace).collect();
        history.replace(json!({"rows": rows}));
        assert_eq!(history.view[0], PAGE);
        history.pin(&format!("run-{PAGE}"));
        history.page = 1;
        assert_eq!(history.view[history.page * PAGE], 0);
        history.pin("run-0");
        history.pins.swap(0, 1);
        history.sort = 1;
        history.query = "run-0".into();
        rows.reverse();
        history.replace(json!({"rows":rows}));
        assert_eq!(history.page, 0);
        assert_eq!(history.view.len(), 1);
        let [a, b] = history.pair().unwrap();
        assert_eq!(a["timestamp"], 0);
        assert_eq!(b["timestamp"], PAGE);
        history.replace(json!({"rows":[trace(0)]}));
        assert!(!history.comparing && history.pair().is_none());
        assert_eq!(history.pins, ["run-0"]);
    }

    #[test]
    fn native_comparison_renders_and_escape_preserves_both_pins() {
        let ctx = egui::Context::default();
        crate::ui::theme(&ctx);
        let icon = crate::ui::icon();
        assert_eq!((icon.width, icon.height, icon.rgba.len()), (256, 256, 256 * 256 * 4));
        let mut history = History::default();
        history.replace(json!({"rows":[trace(0),trace(1)]}));
        history.pin("run-0");
        history.pin("run-1");
        for frame in 0..4 {
            let mut input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800., 570.))),
                ..Default::default()
            };
            if frame == 3 {
                input.events.push(egui::Event::Key {
                    key: egui::Key::Escape,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                });
            }
            let output = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| history.show(ui, false));
            });
            if frame == 2 {
                assert!(history.comparing);
                assert!(output
                    .shapes
                    .iter()
                    .any(|s| matches!(&s.shape,egui::Shape::Text(t) if t.galley.text().contains("Compare saved runs"))));
            }
        }
        assert!(!history.comparing);
        assert_eq!(history.pins, ["run-0", "run-1"]);
    }
}
