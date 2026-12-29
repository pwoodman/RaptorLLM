use super::*;
use std::io::Write;

const PROMPT: &str = "Explain how a binary search works, then give a short pseudocode example and its time complexity.";
const WORKLOAD: &str = "binary-search-v1";

#[derive(Default)]
pub struct Benchmark {
    active: Option<(String, String)>,
    awaiting_trace: Option<(String, String)>,
    latest: Option<Value>,
    name: String,
    baselines: Vec<Value>,
    message: String,
    loaded: bool,
}

fn storage_path() -> Result<std::path::PathBuf, String> {
    raptor_server::history_directory()
        .map(|p| p.join("benchmark-baselines.json"))
        .ok_or_else(|| "State directory unavailable.".into())
}

fn read_baselines(path: &std::path::Path) -> Result<Vec<Value>, String> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.to_string()),
    };
    let data: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if data["version"] != 1 {
        return Err("Unsupported baseline file version.".into());
    }
    if data
        .as_object()
        .is_none_or(|object| object.keys().any(|key| key != "version" && key != "baselines"))
    {
        return Err("Unrecognized baseline file fields; the file was left unchanged.".into());
    }
    data["baselines"].as_array().cloned().ok_or_else(|| "Invalid baseline file.".into())
}

fn save_baseline(path: &std::path::Path, baseline: Value) -> Result<Vec<Value>, String> {
    let directory = path.parent().ok_or("Invalid baseline path")?;
    std::fs::create_dir_all(directory).map_err(|e| e.to_string())?;
    let lock = std::fs::File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(directory.join("benchmark-baselines.lock"))
        .map_err(|e| e.to_string())?;
    lock.try_lock().map_err(|e| format!("Baseline storage is in use: {e}"))?;
    let mut baselines = read_baselines(path)?;
    if baselines.iter().any(|b| b["name"] == baseline["name"]) {
        return Err("A baseline with that name already exists; choose a different name.".into());
    }
    baselines.push(baseline);
    let mut file = tempfile::NamedTempFile::new_in(directory).map_err(|e| e.to_string())?;
    serde_json::to_writer_pretty(&mut file, &json!({"version":1,"baselines":&baselines})).map_err(|e| e.to_string())?;
    file.write_all(b"\n").map_err(|e| e.to_string())?;
    file.as_file().sync_all().map_err(|e| e.to_string())?;
    file.persist(path).map_err(|e| e.to_string())?;
    Ok(baselines)
}

fn record(row: &Value, model: &str) -> Result<Value, String> {
    if row["status"] != "success" || row["model"] != model || row["gen_tokens"].as_u64().unwrap_or(0) == 0 {
        return Err("The matching trace is not a successful generation for the requested model.".into());
    }
    if row["temperature"].as_f64() != Some(0.0)
        || row["top_p"].as_f64() != Some(1.0)
        || row["top_k"].as_u64() != Some(1)
        || row["max_tokens"].as_u64() != Some(96)
        || row["seed"].as_str() != Some("0")
    {
        return Err("The trace does not confirm the fixed benchmark settings.".into());
    }
    let mut trace = serde_json::Map::new();
    for &key in EXPORT_FIELDS {
        if let Some(value) = row.get(key) {
            trace.insert(key.to_owned(), value.clone());
        }
    }
    let hashes = row["model_sha256"]
        .as_array()
        .filter(|hashes| {
            !hashes.is_empty()
                && hashes.iter().all(|hash| {
                    hash.as_str()
                        .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                })
        })
        .cloned();
    let placement = &row["placement"];
    let placement = if ["weights", "kv", "gpu_layers", "total_layers"]
        .iter()
        .all(|key| placement[*key].is_u64())
        && placement["estimated"].is_boolean()
        && (placement["scratch"].is_null() || placement["scratch"].is_u64())
    {
        Some(json!({
            "weights": placement["weights"], "kv": placement["kv"], "scratch": placement["scratch"],
            "gpu_layers": placement["gpu_layers"], "total_layers": placement["total_layers"],
            "estimated": placement["estimated"],
        }))
    } else {
        None
    };
    Ok(json!({
        "workload": WORKLOAD,
        "engine_version": raptor_engine::release_version(),
        "model_sha256": hashes,
        "placement": placement,
        "backend": row["backend"].as_str(),
        "kv_format": row["kv_format"].as_str(),
        "trace": trace,
    }))
}

fn compatibility(a: &Value, b: &Value) -> Vec<&'static str> {
    let mut reasons = warnings(&a["trace"], &b["trace"]);
    if a["workload"].is_null() || a["workload"] != b["workload"] {
        reasons.push("Workload differs or is unknown.");
    }
    if a["model_sha256"].as_array().is_none_or(|a| a.is_empty())
        || b["model_sha256"].as_array().is_none_or(|b| b.is_empty())
        || a["model_sha256"] != b["model_sha256"]
    {
        reasons.push("Full model shard hashes differ or are unavailable.");
    }
    if a["placement"].is_null()
        || b["placement"].is_null()
        || a["placement"]["estimated"] != false
        || b["placement"]["estimated"] != false
        || a["placement"] != b["placement"]
    {
        reasons.push("Placement differs, is estimated, or is unavailable.");
    }
    for (key, reason) in [
        ("backend", "Backend differs or is unavailable."),
        ("kv_format", "KV format differs or is unavailable."),
    ] {
        if txt(&a[key]).is_empty() || txt(&b[key]).is_empty() || a[key] != b[key] {
            reasons.push(reason);
        }
    }
    reasons
}

fn metadata(ui: &mut Ui, record: &Value) {
    ui.label(format!(
        "Context: {} · Backend: {} · KV: {}",
        display(reading(&record["trace"]["num_ctx"]), 0),
        if txt(&record["backend"]).is_empty() {
            "unavailable"
        } else {
            txt(&record["backend"])
        },
        if txt(&record["kv_format"]).is_empty() {
            "unavailable"
        } else {
            txt(&record["kv_format"])
        }
    ));
    if let Some(hashes) = record["model_sha256"].as_array() {
        for (index, hash) in hashes.iter().enumerate() {
            ui.monospace(format!("Shard {} SHA-256: {}", index + 1, txt(hash)));
        }
    } else {
        ui.weak("Full model shard hashes unavailable.");
    }
    if record["placement"].is_null() {
        ui.weak("Request-time placement unavailable.");
    } else {
        ui.label(format!(
            "Placement: {} / {} GPU layers · weights {} bytes · KV {} bytes{}",
            record["placement"]["gpu_layers"],
            record["placement"]["total_layers"],
            record["placement"]["weights"],
            record["placement"]["kv"],
            if record["placement"]["estimated"] == true {
                " (estimated)"
            } else {
                ""
            }
        ));
    }
}

impl Desktop {
    pub(crate) fn benchmark_completed(
        &mut self,
        run_id: String,
        step_index: usize,
        model: String,
        result: Result<String, String>,
        request_id: Option<String>,
    ) {
        if step_index != 0 || self.benchmark.active.as_ref() != Some(&(run_id.clone(), model.clone())) {
            return;
        }
        self.benchmark.active = None;
        match (result, request_id.filter(|id| !id.is_empty())) {
            (Err(error), _) => self.benchmark.message = format!("Benchmark failed: {error}"),
            (Ok(_), None) => self.benchmark.message = "Benchmark failed: the request did not provide a trace ID.".into(),
            (Ok(_), Some(id)) => {
                self.benchmark.awaiting_trace = Some((id, model));
                self.benchmark.message = "Waiting for the matching request trace…".into();
                let path = self.traces.next_request();
                self.get(Job::Traces, &path);
            }
        }
    }

    pub(crate) fn benchmark_ui(&mut self, ui: &mut Ui) {
        if !self.benchmark.loaded {
            self.benchmark.loaded = true;
            match storage_path().and_then(|path| read_baselines(&path)) {
                Ok(data) => self.benchmark.baselines = data,
                Err(error) => self.benchmark.message = format!("Cannot read baselines; existing data was left unchanged: {error}"),
            }
        }
        if let Some((id, model)) = self.benchmark.awaiting_trace.clone() {
            if let Some(row) = self.traces.rows.iter().find(|row| row["id"] == id) {
                self.benchmark.awaiting_trace = None;
                match record(row, &model) {
                    Ok(record) => {
                        self.benchmark.latest = Some(record);
                        self.benchmark.message = "Benchmark trace recorded. Save a named baseline if desired.".into();
                    }
                    Err(error) => self.benchmark.message = error,
                }
            }
        }
        ui.collapsing("Fixed prompt benchmark", |ui| {
            ui.weak("Runs one independent conversation through the normal model-switch and request flow with fixed sampling and a 96-token limit. Results alone do not establish a speedup or output quality.");
            ui.label(format!("Workload: {WORKLOAD}"));
            ui.label(PROMPT);
            let pending = self.benchmark.active.is_some() || self.benchmark.awaiting_trace.is_some();
            if ui.add_enabled(!pending && !self.selected.is_empty(), egui::Button::new("Run benchmark")).clicked() {
                let run_id = uuid::Uuid::new_v4().to_string();
                let model = self.selected.clone();
                self.benchmark.latest = None;
                self.benchmark.active = Some((run_id.clone(), model.clone()));
                if let Err(error) = self.enqueue_benchmark_prompt(run_id, 0, model, PROMPT.into()) {
                    self.benchmark.active = None;
                    self.benchmark.message = format!("Could not start benchmark: {error}");
                } else {
                    self.benchmark.message = "Benchmark requested.".into();
                }
            }
            if self.benchmark.awaiting_trace.is_some() && ui.button("Stop waiting for trace").clicked() {
                self.benchmark.awaiting_trace = None;
                self.benchmark.message = "No result was saved.".into();
            }
            if let Some(latest) = &self.benchmark.latest {
                ui.label(format!("Model: {} · Quantization: {}", txt(&latest["trace"]["model"]), txt(&latest["trace"]["quant"])));
                metadata(ui, latest);
                metrics(ui, &latest["trace"], None);
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.benchmark.name).hint_text("Baseline name"));
                    if ui.button("Save baseline").clicked() {
                        let name = self.benchmark.name.trim();
                        if name.is_empty() {
                            self.benchmark.message = "Enter a baseline name.".into();
                        } else {
                            let mut saved = latest.clone();
                            saved["name"] = json!(name);
                            match storage_path().and_then(|path| save_baseline(&path, saved)) {
                                Ok(data) => {
                                    self.benchmark.baselines = data;
                                    self.benchmark.message = "Baseline saved locally.".into();
                                }
                                Err(error) => self.benchmark.message = format!("Could not save baseline: {error}"),
                            }
                        }
                    }
                });
            }
            for baseline in &self.benchmark.baselines {
                ui.collapsing(format!("Baseline: {}", txt(&baseline["name"])), |ui| {
                    ui.label(format!("Model: {} · Quantization: {}", txt(&baseline["trace"]["model"]), txt(&baseline["trace"]["quant"])));
                    ui.weak(format!("Workload: {} · Engine: {}", txt(&baseline["workload"]), txt(&baseline["engine_version"])));
                    metadata(ui, baseline);
                    if let Some(latest) = &self.benchmark.latest {
                        let reasons = compatibility(baseline, latest);
                        if reasons.is_empty() {
                            ui.weak("Measurements are comparable on recorded fields only. Output parity and hardware conditions are not established.");
                            metrics(ui, &baseline["trace"], Some(&latest["trace"]));
                        } else {
                            ui.weak(format!("Changes hidden: {}", reasons.join(" ")));
                            metrics(ui, &baseline["trace"], None);
                        }
                    } else {
                        metrics(ui, &baseline["trace"], None);
                    }
                });
            }
            if !self.benchmark.message.is_empty() {
                ui.weak(&self.benchmark.message);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baselines_round_trip_without_overwriting_existing_or_damaged_data() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("benchmark-baselines.json");
        let baseline = json!({"name":"control","trace":{"id":"test"}});
        assert_eq!(save_baseline(&path, baseline.clone()).unwrap().len(), 1);
        assert!(save_baseline(&path, baseline).is_err());
        assert_eq!(read_baselines(&path).unwrap().len(), 1);
        std::fs::write(&path, "not valid json").unwrap();
        assert!(save_baseline(&path, json!({"name":"other"})).is_err());
        assert_eq!(std::fs::read_to_string(path).unwrap(), "not valid json");
    }

    #[test]
    fn benchmark_record_requires_successful_matching_trace_and_excludes_content() {
        let mut row = json!({"id":"trace-1","model":"m","status":"success","gen_tokens":10,
            "prompt":"sensitive","reply":"sensitive","quant":"Q4", "temperature":0.0,
            "top_p":1.0, "top_k":1, "max_tokens":96, "seed":"0"});
        let result = record(&row, "m").unwrap();
        assert!(!result.to_string().contains("sensitive"));
        assert!(result["model_sha256"].is_null());
        assert!(record(&row, "other").is_err());
        row["status"] = json!("cancelled");
        assert!(record(&row, "m").is_err());
    }

    #[test]
    fn compatibility_requires_full_hashes_real_placement_and_matching_settings() {
        let row = json!({"id":"a", "model":"m", "quant":"Q4", "status":"success",
            "source":"UI Chat", "endpoint":"/v1/chat/completions", "choices":1, "stream":true,
            "prompt_tokens":50, "cached_tokens":0, "gen_tokens":10, "num_ctx":4096,
            "temperature":0.0, "top_p":1.0, "top_k":1, "max_tokens":96, "seed":"0",
            "model_sha256":["a".repeat(64)], "backend":"Vulkan", "kv_format":"q4",
            "placement":{"weights":100,"kv":20,"scratch":3,"gpu_layers":10,"total_layers":10,"estimated":false}});
        let a = record(&row, "m").unwrap();
        assert!(compatibility(&a, &a).is_empty());
        let mut b = a.clone();
        b["model_sha256"] = Value::Null;
        assert!(!compatibility(&a, &b).is_empty());
        b = a.clone();
        b["placement"]["gpu_layers"] = json!(5);
        assert!(!compatibility(&a, &b).is_empty());
        b = a.clone();
        b["trace"]["num_ctx"] = json!(2048);
        assert!(!compatibility(&a, &b).is_empty());
    }
}
