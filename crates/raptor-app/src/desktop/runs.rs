//! Compare only journal data. Never associate a past request with live device readings.
use super::*;

#[path = "benchmark.rs"]
mod benchmark;
pub use benchmark::Benchmark;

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
    ("ttft_ms", "Longest time to first token"),
    ("duration_ms", "Longest duration"),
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
    cursor: Option<String>,
    has_more: bool,
    samples: std::collections::VecDeque<[Option<f64>; 6]>,
    summaries: Vec<(String, String)>,
    export_message: String,
    filters: Filters,
}

#[derive(Default)]
struct Filters {
    model: String,
    source: String,
    status: String,
    from_ms: String,
    to_ms: String,
    min_ttft: String,
    max_ttft: String,
    min_duration: String,
    max_duration: String,
}

impl Filters {
    fn matches(&self, row: &Value) -> bool {
        let text =
            |filter: &str, key: &str| filter.trim().is_empty() || txt(&row[key]).to_lowercase().contains(&filter.trim().to_lowercase());
        let bound = |filter: &str, key: &str, minimum: bool| {
            if filter.trim().is_empty() {
                return true;
            }
            match (filter.trim().parse::<f64>(), reading(&row[key])) {
                (Ok(limit), Some(value)) if limit.is_finite() && limit >= 0. => {
                    if minimum {
                        value >= limit
                    } else {
                        value <= limit
                    }
                }
                _ => false,
            }
        };
        text(&self.model, "model")
            && text(&self.source, "source")
            && text(&self.status, "status")
            && bound(&self.from_ms, "timestamp", true)
            && bound(&self.to_ms, "timestamp", false)
            && bound(&self.min_ttft, "ttft_ms", true)
            && bound(&self.max_ttft, "ttft_ms", false)
            && bound(&self.min_duration, "duration_ms", true)
            && bound(&self.max_duration, "duration_ms", false)
    }
}

const EXPORT_FIELDS: &[&str] = &[
    "id",
    "timestamp",
    "model",
    "quant",
    "source",
    "endpoint",
    "status",
    "http_status",
    "prompt_tokens",
    "gen_tokens",
    "cached_tokens",
    "prompt_speed",
    "gen_speed",
    "ttft_ms",
    "duration_ms",
    "num_ctx",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "choices",
    "stream",
    "reasoning_effort",
    "reasoning_max_tokens",
    "stop_reason",
];

fn export_rows(rows: &[Value], view: &[usize], csv: bool) -> Result<Vec<u8>, serde_json::Error> {
    let selected: Vec<Value> = view
        .iter()
        .map(|&i| {
            let mut object = serde_json::Map::new();
            for &key in EXPORT_FIELDS {
                if let Some(value) = rows[i].get(key) {
                    if value.is_string() || value.is_number() || value.is_boolean() || value.is_null() {
                        object.insert(key.to_owned(), value.clone());
                    }
                }
            }
            Value::Object(object)
        })
        .collect();
    if !csv {
        return serde_json::to_vec_pretty(&selected);
    }
    let escape_cell = |value: String| {
        let mut text = value;
        if matches!(text.trim_start().chars().next(), Some('=' | '+' | '-' | '@'))
            || matches!(text.chars().next(), Some('\t' | '\r' | '\n'))
        {
            text.insert(0, '\'');
        }
        format!("\"{}\"", text.replace('"', "\"\""))
    };
    let mut output = EXPORT_FIELDS.join(",");
    output.push_str("\r\n");
    for row in selected {
        let cells: Vec<_> = EXPORT_FIELDS
            .iter()
            .map(|key| {
                let value = &row[*key];
                escape_cell(match value {
                    Value::Null => String::new(),
                    Value::String(s) => s.clone(),
                    _ => value.to_string(),
                })
            })
            .collect();
        output.push_str(&cells.join(","));
        output.push_str("\r\n");
    }
    Ok(output.into_bytes())
}

fn numeric_fields(value: &Value, keys: &[&str]) -> Value {
    let mut result = serde_json::Map::new();
    for &key in keys {
        if value[key].is_number() {
            result.insert(key.to_owned(), value[key].clone());
        }
    }
    Value::Object(result)
}

fn matching_profile<'a>(status: &Value, profile: &'a Value) -> Option<&'a Value> {
    let active_id = status["active"]["load_id"].as_u64()?;
    (profile["id"].as_u64() == Some(active_id)).then_some(profile)
}

fn private_diagnostics(status: &Value, profile: &Value, rows: &[Value]) -> Value {
    let profile = matching_profile(status, profile).unwrap_or(&Value::Null);
    let traces: Vec<_> = rows
        .iter()
        .rev()
        .take(100)
        .map(|row| {
            numeric_fields(
                row,
                &[
                    "timestamp",
                    "prompt_tokens",
                    "gen_tokens",
                    "cached_tokens",
                    "prompt_speed",
                    "gen_speed",
                    "ttft_ms",
                    "queue_wait_ms",
                    "active_slots",
                    "ready_ms",
                    "prompt_ms",
                    "decode_ms",
                    "duration_ms",
                    "kv_pages",
                    "kv_capacity",
                    "expert_cache_hits",
                    "expert_cache_misses",
                    "expert_cache_fill_bytes",
                    "pager_hits",
                    "pager_misses",
                    "pager_evictions",
                ],
            )
        })
        .collect();
    let mut gpu = numeric_fields(
        &status["gpu"],
        &[
            "vram_total_bytes",
            "vram_used_bytes",
            "gtt_total_bytes",
            "gtt_used_bytes",
            "gpu_busy_percent",
            "memory_busy_percent",
            "power_watts",
            "temp_celsius",
        ],
    );
    if status["gpu"]["core_available"] != true {
        gpu.as_object_mut().unwrap().remove("gpu_busy_percent");
    }
    for key in ["power_watts", "temp_celsius"] {
        if reading(&gpu[key]).is_none_or(|n| n == 0.) {
            gpu.as_object_mut().unwrap().remove(key);
        }
    }
    let layers: Vec<_> = profile["layers"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|layer| {
            json!({
                "layer": numeric_fields(layer, &["ms", "faults"]),
                "upload": numeric_fields(&layer["upload"], &["copy_ms", "wait_ms", "device_bytes", "host_bytes"])
            })
        })
        .collect();
    json!({
        "schema": 1,
        "engine_version": raptor_engine::release_version(),
        "gpu": gpu,
        "placement": numeric_fields(&status["active"]["allocation"], &["weights", "kv", "scratch", "gpu_layers", "total_layers"]),
        "profile": numeric_fields(profile, &["file_bytes", "total_ms", "open_ms", "plan_ms", "executor_ms"]),
        "profile_layers": layers,
        "cache": numeric_fields(&status["active"], &["pager_used_pages", "kv_pages", "kv_capacity", "pager_hits",
            "pager_misses", "pager_evictions", "pager_allocs"]),
        "expert_cache": numeric_fields(&status["active"]["expert_cache"], &["hits", "misses", "fill_bytes"]),
        "batch": numeric_fields(status, &["batch_queue_len"]),
        "recent_traces": traces,
    })
}

fn reading(value: &Value) -> Option<f64> {
    value.as_f64().filter(|n| n.is_finite() && *n >= 0.)
}

fn display(value: Option<f64>, digits: usize) -> String {
    value.map(|n| format!("{n:.digits$}")).unwrap_or_else(|| "—".into())
}

pub(super) fn scalar_text(value: &Value) -> String {
    match value {
        Value::String(s) if !s.is_empty() => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(value) => (if *value { "yes" } else { "no" }).into(),
        _ => "unavailable".into(),
    }
}

fn cpu_fallback_label(layer: &Value) -> &'static str {
    match layer["cpu_work"].as_bool() {
        Some(true) => "flagged",
        Some(false) => "not flagged",
        None => "unavailable",
    }
}

fn cache_layer_rows(profile: &Value) -> Vec<(u64, &Value)> {
    profile["cache_layers"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let pair = entry.as_array().filter(|pair| pair.len() == 2)?;
            Some((pair[0].as_u64()?, pair[1].as_object().map(|_| &pair[1])?))
        })
        .collect()
}

fn cache_layer_table(ui: &mut Ui, rows: &[(u64, &Value)]) {
    egui::Grid::new(ui.id().with("cache-layers")).striped(true).show(ui, |ui| {
        ui.strong("Layer");
        ui.strong("Hits");
        ui.strong("Misses");
        ui.strong("Fill bytes");
        ui.end_row();
        for (index, cache) in rows {
            ui.label(index.to_string());
            ui.label(scalar_text(&cache["hits"]));
            ui.label(scalar_text(&cache["misses"]));
            ui.label(scalar_text(&cache["fill_bytes"]));
            ui.end_row();
        }
    });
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

fn percent_of(part: &Value, whole: &Value) -> Option<f64> {
    let (part, whole) = (reading(part)?, reading(whole)?);
    (whole > 0. && part <= whole).then(|| part * 100. / whole)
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

fn percentile(values: &mut [f64], percent: usize) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    Some(values[((values.len() * percent).div_ceil(100)).saturating_sub(1)])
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
                ("queue_wait_ms", "Queue wait (ms)", 1),
                ("active_slots", "Active slots at admission", 0),
                ("ready_ms", "Ready from request start (ms)", 1),
                ("load_ms", "Load (ms)", 1),
                ("prompt_ms", "Prefill (ms)", 1),
                ("decode_ms", "Decode (ms)", 1),
                ("duration_ms", "Request duration (ms)", 1),
                ("kv_pages", "Pager used at admission (pages)", 0),
                ("kv_capacity", "Pager capacity at admission (pages)", 0),
                ("prompt_tokens", "Prompt tokens", 0),
                ("cached_tokens", "Cached tokens", 0),
                ("gen_tokens", "Generated tokens", 0),
            ] {
                metric(ui, label, reading(&a[key]), reading(&other[key]), digits);
            }
            metric(
                ui,
                "Cached prompt (%)",
                percent_of(&a["cached_tokens"], &a["prompt_tokens"]),
                percent_of(&other["cached_tokens"], &other["prompt_tokens"]),
                1,
            );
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
                metric(
                    ui,
                    "Acceptance (%)",
                    percent_of(&x["accepted"], &x["proposed"]),
                    percent_of(&y["accepted"], &y["proposed"]),
                    1,
                );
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
    ui.weak("Admission pager counts exclude executor-owned contiguous KV. Ready, prefill and decode measurements can overlap; do not add them as independent phases.");
    for (label, row) in [("A", a), ("B", other)] {
        if label == "B" && b.is_none() {
            continue;
        }
        let drive = &row["drafting"]["drive"];
        if let (Some(proposed), Some(accepted)) = (drive["proposed"].as_u64(), drive["accepted"].as_u64()) {
            ui.label(format!(
                "{label} Drive: {accepted} accepted / {proposed} proposed{}",
                if proposed == 0 { " (idle)" } else { "" }
            ));
        } else {
            ui.weak(format!("{label} Drive activity unavailable"));
        }
        if let Some(reasons) = row["drafting"]["drive_abstain_reasons"].as_object() {
            for (reason, count) in reasons {
                if let Some(count) = count.as_u64() {
                    ui.label(format!("Drive abstained: {} ({count})", reason.replace('_', " ")));
                }
            }
        } else {
            ui.weak("Drive abstain reasons unavailable");
        }
        if let Some(scan) = reading(&row["drafting"]["drive_scan_ms"]) {
            ui.label(format!("Drive scan: {scan:.2} ms"));
        }
        let positions = &row["drafting"]["drive_positions"];
        if let (Some(proposed), Some(accepted)) = (positions["proposed"].as_array(), positions["accepted"].as_array()) {
            ui.collapsing(format!("{label} Drive positions"), |ui| {
                for (index, (p, a)) in proposed.iter().zip(accepted).enumerate() {
                    ui.label(format!(
                        "Position {}: {} accepted / {} proposed",
                        index + 1,
                        scalar_text(a),
                        scalar_text(p)
                    ));
                }
            });
        }
        if let Some(entries) = row["drafting"]["drive_attribution"]["entries"].as_array() {
            ui.collapsing(format!("{label} Drive attribution"), |ui| {
                ui.weak("Identifiers are pack-scoped. Counts refer to verified proposals, not speedup.");
                for entry in entries {
                    let Some(pair) = entry.as_array().filter(|v| v.len() == 2) else {
                        continue;
                    };
                    let (key, counters) = (&pair[0], &pair[1]);
                    ui.label(format!(
                        "Route {} · matched {} · rule {} · {}",
                        scalar_text(&key["route_profile"]),
                        scalar_text(&key["matched_profile"]),
                        scalar_text(&key["rule_id"]),
                        scalar_text(&key["kind"])
                    ));
                    if let (Some(proposed), Some(accepted)) = (counters["proposed"].as_array(), counters["accepted"].as_array()) {
                        for (index, (p, a)) in proposed.iter().zip(accepted).enumerate() {
                            ui.weak(format!("Position {}: {} / {}", index + 1, scalar_text(a), scalar_text(p)));
                        }
                    }
                }
                let overflow = &row["drafting"]["drive_attribution"]["overflow"];
                if let (Some(proposed), Some(accepted)) = (overflow["proposed"].as_array(), overflow["accepted"].as_array()) {
                    ui.label("Other attribution (bounded overflow)");
                    for (index, (p, a)) in proposed.iter().zip(accepted).enumerate() {
                        ui.weak(format!("Position {}: {} / {}", index + 1, scalar_text(a), scalar_text(p)));
                    }
                }
            });
        }
    }
    ui.weak("A dash indicates unavailable data or an undefined comparison.");
}

/// Shared status view, using only fields provided by the sampled status response.
pub fn utilization(ui: &mut Ui, status: &Value, profile: &Value) {
    let stale_profile = !profile.is_null() && matching_profile(status, profile).is_none();
    let profile = matching_profile(status, profile).unwrap_or(&Value::Null);
    let gpu = &status["gpu"];
    ui.heading("Utilization");
    if stale_profile {
        ui.weak("The saved load profile does not match the active load. Load the engine profile again.");
    }
    if gpu.is_null() {
        ui.weak("GPU telemetry unavailable");
    } else {
        if gpu["core_available"] == true {
            ui.label(format!("GPU busy: {}%", display(reading(&gpu["gpu_busy_percent"]), 0)));
        } else {
            ui.weak("GPU busy unavailable");
        }
        for (key, label, unit) in [
            ("memory_busy_percent", "Memory busy", "%"),
            ("temp_celsius", "Temperature", " °C"),
            ("power_watts", "Power", " W"),
        ] {
            let value = reading(&gpu[key]).filter(|n| key == "memory_busy_percent" || *n > 0.);
            ui.label(format!("{label}: {}{unit}", display(value, 1)));
        }
        for (used, total, label) in [
            ("vram_used_bytes", "vram_total_bytes", "VRAM"),
            ("gtt_used_bytes", "gtt_total_bytes", "GTT"),
        ] {
            match (reading(&gpu[used]), reading(&gpu[total]).filter(|n| *n > 0.)) {
                (Some(used), Some(total)) => {
                    ui.add(egui::ProgressBar::new((used / total).clamp(0., 1.) as f32).text(format!(
                        "{label}: {:.2} / {:.2} GB",
                        used / 1e9,
                        total / 1e9
                    )));
                }
                _ => {
                    ui.weak(format!("{label}: unavailable"));
                }
            }
        }
    }
    let active = &status["active"];
    if let Some(queue) = status["batch_queue_len"].as_u64() {
        ui.label(format!("Native batch queue: {queue}"));
    }
    if !active.is_null() {
        if active["generating"] == true {
            ui.weak("Engine cache and placement are the last idle snapshot.");
        }
        ui.collapsing("Placement and cache", |ui| {
            if let (Some(used), Some(capacity)) = (
                reading(&active["pager_used_pages"]),
                reading(&active["kv_pages"]).filter(|n| *n > 0.),
            ) {
                ui.add(
                    egui::ProgressBar::new((used / capacity).clamp(0., 1.) as f32)
                        .text(format!("Engine pager: {used:.0} / {capacity:.0} pages")),
                );
                ui.weak("Does not include executor-owned contiguous KV.");
            } else {
                ui.weak("Engine pager occupancy unavailable");
            }
            for (key, label) in [
                ("backend", "Backend"),
                ("kv_format", "KV format"),
                ("kv_pages", "Pager capacity (pages)"),
                ("kv_capacity", "KV token capacity"),
                ("estimated_vram_bytes", "Estimated VRAM bytes"),
                ("pager_hits", "Pager hits"),
                ("pager_misses", "Pager misses"),
                ("pager_evictions", "Pager evictions"),
            ] {
                ui.label(format!("{label}: {}", scalar_text(&active[key])));
            }
            let cache = &active["expert_cache"];
            if !cache.is_null() {
                ui.label(format!(
                    "Expert cache: {} hits / {} misses, {} bytes filled",
                    scalar_text(&cache["hits"]),
                    scalar_text(&cache["misses"]),
                    scalar_text(&cache["fill_bytes"])
                ));
            } else {
                ui.weak("Expert cache counters unavailable");
            }
            if active["allocation"].is_object() {
                egui::Grid::new(ui.id().with("allocation")).striped(true).show(ui, |ui| {
                    for (key, label) in [
                        ("weights", "Weights (bytes)"),
                        ("kv", "KV (bytes)"),
                        ("scratch", "Scratch (bytes)"),
                        ("gpu_layers", "GPU layers"),
                        ("total_layers", "Total layers"),
                        ("estimated", "Estimated"),
                    ] {
                        ui.label(label);
                        ui.label(scalar_text(&active["allocation"][key]));
                        ui.end_row();
                    }
                });
            } else {
                ui.weak("Allocation details unavailable");
            }
        });
    } else {
        ui.weak("Placement and cache unavailable without an active model.");
    }
    let totals = &status["telemetry"]["history"];
    if !totals.is_null() {
        ui.collapsing("Recorded request and cache coverage", |ui| {
            ui.label(format!(
                "{} retained attempts, {} successful",
                scalar_text(&totals["attempts"]),
                scalar_text(&totals["success"])
            ));
            ui.label(format!(
                "Sources: chat {} · CLI {} · local API {} · other {}",
                scalar_text(&totals["ui_chat"]),
                scalar_text(&totals["cli"]),
                scalar_text(&totals["local_api"]),
                scalar_text(&totals["other"])
            ));
            ui.label(format!(
                "Recorded input tokens: {} across {} attempts · output tokens: {} across {} attempts",
                scalar_text(&totals["prompt_tokens"]),
                scalar_text(&totals["prompt_records"]),
                scalar_text(&totals["generated_tokens"]),
                scalar_text(&totals["generated_records"])
            ));
            match (
                reading(&totals["cached_tokens"]),
                reading(&totals["cache_prompt_tokens"]).filter(|n| *n > 0.),
            ) {
                (Some(cached), Some(prompt)) => ui.label(format!(
                    "Cached-token ratio: {:.1}% across {} recorded attempts",
                    cached / prompt * 100.,
                    scalar_text(&totals["cache_records"])
                )),
                _ => ui.weak("Cached-token ratio unavailable"),
            };
            if let Some(buckets) = totals["ttft_buckets"].as_array().filter(|b| b.len() == 6) {
                ui.collapsing("First-token latency distribution", |ui| {
                    for (label, count) in ["< 100 ms", "100–499 ms", "500–999 ms", "1–4.9 s", "5–9.9 s", "≥ 10 s"]
                        .iter()
                        .zip(buckets)
                    {
                        ui.label(format!("{label}: {}", scalar_text(count)));
                    }
                    ui.weak("Only requests with a recorded first-token time are counted.");
                });
            }
            ui.weak("Retained history is capped and only includes recorded values. Source coverage is not a process lifetime total.");
        });
    }
    if !profile.is_null() {
        ui.collapsing("Load profile", |ui| {
            for (key, label) in [
                ("total_ms", "Total"),
                ("open_ms", "Open"),
                ("plan_ms", "Plan"),
                ("executor_ms", "Executor"),
            ] {
                ui.label(format!("{label}: {} ms", display(reading(&profile[key]), 1)));
            }
            if let Some(layers) = profile["layers"].as_array() {
                ui.weak("Layer duration bars share a scale. Upload copy and wait can overlap other work; bars are not a timeline.");
                let max_ms = layers
                    .iter()
                    .filter_map(|layer| reading(&layer["ms"]))
                    .fold(0.0_f64, f64::max)
                    .max(1.);
                egui::Grid::new(ui.id().with("layers")).striped(true).show(ui, |ui| {
                    ui.strong("Layer / CPU fallback");
                    ui.strong("Load duration");
                    ui.strong("Faults");
                    ui.strong("Copy / wait ms");
                    ui.strong("Device / host bytes");
                    ui.end_row();
                    for (index, layer) in layers.iter().enumerate() {
                        ui.label(format!("{index} / {}", cpu_fallback_label(layer)));
                        if let Some(ms) = reading(&layer["ms"]) {
                            ui.add(
                                egui::ProgressBar::new((ms / max_ms) as f32)
                                    .desired_width(120.)
                                    .text(format!("{ms:.1} ms")),
                            );
                        } else {
                            ui.weak("—");
                        }
                        ui.label(display(reading(&layer["faults"]), 0));
                        ui.label(format!(
                            "{} / {}",
                            display(reading(&layer["upload"]["copy_ms"]), 1),
                            display(reading(&layer["upload"]["wait_ms"]), 1)
                        ));
                        ui.label(format!(
                            "{} / {}",
                            display(reading(&layer["upload"]["device_bytes"]), 0),
                            display(reading(&layer["upload"]["host_bytes"]), 0)
                        ));
                        ui.end_row();
                    }
                });
                if layers.is_empty() {
                    ui.weak("Per-layer load measurements unavailable for this executor.");
                }
            } else {
                ui.weak("Per-layer load measurements unavailable.");
            }
            ui.weak("CPU fallback is shown only when the loader marks it; an unmarked layer does not prove CPU work was absent.");
            let cache_layers = cache_layer_rows(profile);
            if cache_layers.is_empty() {
                ui.weak("Per-layer expert cache counters unavailable.");
            } else {
                ui.collapsing("Per-layer expert cache counters", |ui| {
                    cache_layer_table(ui, &cache_layers);
                });
                ui.weak("Expert cache counters are from the idle snapshot at profile fetch and may have changed since.");
            }
            ui.weak("Faults are process-wide and include soft faults, not just disk reads.");
        });
    } else if !stale_profile && !active.is_null() {
        ui.weak("Load profile not requested or unavailable.");
    }
}

impl History {
    pub(super) fn last_request_for(&self, model: &str) -> Option<u64> {
        self.rows
            .iter()
            .filter(|row| row["model"].as_str() == Some(model))
            .filter_map(|row| row["timestamp"].as_u64())
            .max()
    }

    pub fn sample_status(&mut self, status: &Value) {
        let gpu = &status["gpu"];
        let busy = (gpu["core_available"] == true).then(|| reading(&gpu["gpu_busy_percent"])).flatten();
        let model = status["active"]["id"].as_str();
        let recent = model.and_then(|id| {
            self.rows
                .iter()
                .rev()
                .find(|row| row["model"].as_str() == Some(id) && row["status"] == "success")
        });
        let totals = &status["telemetry"]["history"];
        let ratio = reading(&totals["cached_tokens"])
            .zip(reading(&totals["cache_prompt_tokens"]).filter(|n| *n > 0.))
            .map(|(cached, prompt)| 100. * cached / prompt);
        self.samples.push_back([
            busy,
            reading(&gpu["vram_used_bytes"]),
            reading(&status["active"]["pager_used_pages"]),
            recent.and_then(|r| reading(&r["prompt_speed"])),
            recent.and_then(|r| reading(&r["gen_speed"])),
            ratio,
        ]);
        if self.samples.len() > 120 {
            self.samples.pop_front();
        }
    }

    pub fn charts(&self, ui: &mut Ui) {
        ui.collapsing("Recent status samples", |ui| {
            ui.weak("GPU and pager follow status polls. Speed is the last completed request, not live throughput; cache ratio covers retained measured history. Pager may be the last idle snapshot.");
            for (index, label) in [(0, "GPU busy (%)"), (1, "VRAM used (bytes)"), (2, "Engine pager used (pages)"),
                (3, "Last prefill (tok/s)"), (4, "Last decode (tok/s)"), (5, "Recorded cached-token ratio (%)")] {
                ui.label(label);
                let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width().min(420.), 38.), egui::Sense::hover());
                let max = self.samples.iter().filter_map(|s| s[index]).fold(0.0_f64, f64::max).max(1.);
                let n = self.samples.len().saturating_sub(1).max(1) as f32;
                let mut previous = None;
                for (i, sample) in self.samples.iter().enumerate() {
                    if let Some(value) = sample[index] {
                        let point = egui::pos2(rect.left() + rect.width() * i as f32 / n,
                            rect.bottom() - rect.height() * (value / max) as f32);
                        if let Some(last) = previous {
                            ui.painter().line_segment([last, point], egui::Stroke::new(1.5_f32, MINT));
                        }
                        previous = Some(point);
                    } else {
                        previous = None;
                    }
                }
            }
        });
    }

    pub fn export_controls(&mut self, ui: &mut Ui, status: &Value, profile: &Value) {
        if ui
            .button("Export private diagnostics…")
            .on_hover_text("Local JSON only. Names, paths, prompts and replies are excluded.")
            .clicked()
        {
            if let Some(path) = rfd::FileDialog::new()
                .set_file_name(&super::interface::layout().dialogs[2])
                .save_file()
            {
                use std::io::Write;
                let result = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(path)
                    .and_then(|mut file| {
                        let data =
                            serde_json::to_vec_pretty(&private_diagnostics(status, profile, &self.rows)).map_err(std::io::Error::other)?;
                        file.write_all(&data)
                    });
                self.export_message = match result {
                    Ok(()) => "Diagnostics saved locally.".into(),
                    Err(err) => format!("Could not save diagnostics: {err}. Choose a new filename."),
                };
            }
        }
        if !self.export_message.is_empty() {
            ui.weak(&self.export_message);
        }
    }

    pub fn replace(&mut self, mut page: Value) {
        let rows = page
            .get_mut("rows")
            .and_then(Value::as_array_mut)
            .map(std::mem::take)
            .unwrap_or_default();
        if rows.is_empty() && !page["after"].is_null() {
            self.has_more = false;
            return;
        }
        if page["after"].is_null() {
            self.rows.clear();
        }
        self.rows.extend(rows);
        if self.rows.len() > 25_000 {
            self.rows.drain(..self.rows.len() - 25_000);
        }
        self.cursor = self.rows.last().and_then(|row| row["id"].as_str()).map(str::to_owned);
        self.has_more = page["has_more"].as_bool().unwrap_or(false);
        if !self.has_more {
            self.pins.retain(|id| self.rows.iter().any(|r| r["id"] == *id));
            self.comparing &= self.pins.len() == 2;
        }
        self.rebuild();
    }

    pub fn next_request(&self) -> String {
        match &self.cursor {
            Some(id) => format!("traces?limit=500&after={}", escape(id)),
            None => "traces?limit=500".into(),
        }
    }

    pub fn has_more(&self) -> bool {
        self.has_more
    }

    // Sorting 25,000 journal entries on every repaint would stall the window.
    fn rebuild(&mut self) {
        let mut groups: std::collections::BTreeMap<(String, String), Vec<&Value>> = std::collections::BTreeMap::new();
        for row in &self.rows {
            groups
                .entry((txt(&row["model"]).to_owned(), txt(&row["quant"]).to_owned()))
                .or_default()
                .push(row);
        }
        self.summaries = groups
            .into_iter()
            .map(|((model, quant), rows)| {
                let successes = rows.iter().filter(|r| r["status"] == "success").count();
                let mut ttft: Vec<_> = rows.iter().filter_map(|r| reading(&r["ttft_ms"])).collect();
                let mut decode: Vec<_> = rows.iter().filter_map(|r| reading(&r["gen_speed"])).collect();
                let ttft_median = percentile(&mut ttft, 50);
                let ttft_p90 = percentile(&mut ttft, 90);
                let decode_median = percentile(&mut decode, 50);
                let decode_p90 = percentile(&mut decode, 90);
                let acceptance = SOURCES
                    .iter()
                    .filter_map(|&(key, label)| {
                        let (accepted, proposed) = rows.iter().fold((0_u128, 0_u128), |(accepted, proposed), row| {
                            let counters = &row["drafting"][key];
                            match (counters["accepted"].as_u64(), counters["proposed"].as_u64()) {
                                (Some(a), Some(p)) if p > 0 && a <= p => (accepted + u128::from(a), proposed + u128::from(p)),
                                _ => (accepted, proposed),
                            }
                        });
                        (proposed > 0).then(|| format!("{label} {accepted}/{proposed} ({:.1}%)", accepted as f64 * 100. / proposed as f64))
                    })
                    .collect::<Vec<_>>();
                let acceptance = if acceptance.is_empty() {
                    "Draft acceptance unavailable".into()
                } else {
                    format!("Draft acceptance: {}", acceptance.join(" · "))
                };
                (
                    format!("{model} · {quant}: {} requests, {successes} successful", rows.len()),
                    format!(
                        "TTFT median/p90 {} / {} ms · decode median/p90 {} / {} tok/s\n{acceptance}",
                        display(ttft_median, 1),
                        display(ttft_p90, 1),
                        display(decode_median, 1),
                        display(decode_p90, 1)
                    ),
                )
            })
            .collect();
        let q = self.query.trim().to_lowercase();
        self.view = (0..self.rows.len())
            .filter(|&i| {
                self.filters.matches(&self.rows[i])
                    && (q.is_empty()
                        || ["id", "model", "source", "status", "quant"]
                            .iter()
                            .any(|&key| txt(&self.rows[i][key]).to_lowercase().contains(&q)))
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

    pub fn restore_pins(&mut self, pins: Vec<String>) {
        self.pins.clear();
        for pin in pins {
            if !pin.is_empty() && !self.pins.contains(&pin) && self.pins.len() < 2 {
                self.pins.push(pin);
            }
        }
    }

    pub fn pins(&self) -> Vec<String> {
        self.pins.clone()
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
        ui.collapsing("Per-model summary", |ui| {
            for (title, values) in &self.summaries {
                ui.label(title);
                ui.weak(values);
            }
            ui.weak("Summaries cover loaded history, including failed attempts. Draft acceptance is total accepted / total proposed per source; missing, invalid and zero-proposal records are excluded.");
        });
        let mut filters_changed = false;
        ui.collapsing("Filters", |ui| {
            ui.weak(
                "Text filters match substrings. Dates are Unix milliseconds; numeric bounds are inclusive. Invalid bounds match no runs.",
            );
            egui::Grid::new("run-filters").num_columns(4).show(ui, |ui| {
                for (label, value) in [
                    ("Model", &mut self.filters.model),
                    ("Source", &mut self.filters.source),
                    ("Status", &mut self.filters.status),
                    ("From (Unix ms)", &mut self.filters.from_ms),
                    ("To (Unix ms)", &mut self.filters.to_ms),
                    ("Min TTFT (ms)", &mut self.filters.min_ttft),
                    ("Max TTFT (ms)", &mut self.filters.max_ttft),
                    ("Min duration (ms)", &mut self.filters.min_duration),
                    ("Max duration (ms)", &mut self.filters.max_duration),
                ] {
                    ui.label(label);
                    filters_changed |= ui.add(egui::TextEdit::singleline(value).desired_width(110.)).changed();
                    ui.end_row();
                }
            });
            if ui.button("Clear filters").clicked() {
                self.filters = Filters::default();
                filters_changed = true;
            }
        });
        if filters_changed {
            self.page = 0;
            self.rebuild();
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
            ui.weak("Export filtered, loaded history locally (includes model names).");
            for (label, csv) in [("Export JSON…", false), ("Export CSV…", true)] {
                if ui.button(label).clicked() {
                    let filename = if csv { "raptor-runs.csv" } else { "raptor-runs.json" };
                    if let Some(path) = rfd::FileDialog::new().set_file_name(filename).save_file() {
                        use std::io::Write;
                        let result = export_rows(&self.rows, &self.view, csv)
                            .map_err(std::io::Error::other)
                            .and_then(|bytes| {
                                std::fs::OpenOptions::new()
                                    .write(true)
                                    .create_new(true)
                                    .open(path)
                                    .and_then(|mut file| file.write_all(&bytes))
                            });
                        self.export_message = match result {
                            Ok(()) => "History saved locally.".into(),
                            Err(error) => format!("Could not save history: {error}. Choose a new filename."),
                        };
                    }
                }
            }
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

    #[test]
    fn filters_export_and_last_use_only_include_loaded_matching_rows() {
        let mut history = History::default();
        let mut a = trace(0);
        a["ttft_ms"] = json!(100);
        a["duration_ms"] = json!(200);
        a["prompt"] = json!("secret prompt");
        a["model"] = json!("=fixture");
        let mut b = trace(1);
        b["ttft_ms"] = json!(300);
        b["duration_ms"] = json!(500);
        history.replace(json!({"rows":[a,b]}));
        assert_eq!(history.last_request_for("fixture"), Some(1));
        assert_eq!(history.last_request_for("missing"), None);
        history.filters.min_ttft = "50".into();
        history.filters.max_duration = "250".into();
        history.rebuild();
        assert_eq!(history.view.len(), 1);
        let json = String::from_utf8(export_rows(&history.rows, &history.view, false).unwrap()).unwrap();
        assert!(!json.contains("secret prompt"));
        let csv = String::from_utf8(export_rows(&history.rows, &history.view, true).unwrap()).unwrap();
        assert!(csv.contains("\"'=fixture\""));
        history.filters.min_ttft = "invalid".into();
        history.rebuild();
        assert!(history.view.is_empty());
    }

    #[test]
    fn restored_pins_are_bounded_and_unique() {
        let mut history = History::default();
        history.restore_pins(vec!["a".into(), "a".into(), "b".into(), "c".into()]);
        assert_eq!(history.pins(), vec!["a", "b"]);
    }

    #[test]
    fn model_summaries_weight_acceptance_by_proposed_drafts() {
        let mut history = History::default();
        let mut a = trace(0);
        a["drafting"] = json!({"mtp":{"accepted":1,"proposed":1}, "drive":{"accepted":0,"proposed":2}});
        let mut b = trace(1);
        b["drafting"] = json!({"mtp":{"accepted":1,"proposed":9}, "drive":{"accepted":2,"proposed":2}});
        let mut c = trace(2);
        c["drafting"] = json!({"mtp":{"accepted":99,"proposed":0}, "drive":{"accepted":4,"proposed":3}});
        let mut other = trace(3);
        other["quant"] = json!("Q8");
        history.replace(json!({"rows":[a,b,c,other]}));
        let summary = history.summaries.iter().find(|(title, _)| title.contains("Q4")).unwrap();
        assert!(summary.1.contains("Native MTP 2/10 (20.0%)"));
        assert!(summary.1.contains("Raptor Drive 2/4 (50.0%)"));
        let other_summary = history.summaries.iter().find(|(title, _)| title.contains("Q8")).unwrap();
        assert!(other_summary.1.contains("Native MTP 8/15 (53.3%)"));
    }

    #[test]
    fn diagnostics_only_copies_approved_numeric_fields() {
        let data = private_diagnostics(
            &json!({"gpu":{"core_available":false,"gpu_busy_percent":0,"vram_used_bytes":42,"path":"private/path"},
                "active":{"load_id":7,"allocation":{"weights":99,"model":"private model"}}}),
            &json!({"id":7,"total_ms":10,"prompt":"private prompt","layers":[{"ms":5,"path":"private/path","upload":{"copy_ms":2,"text":"private text"}}]}),
            &[json!({"prompt_tokens":7,"model":"private model","text":"private reply","endpoint":"private/path"})],
        );
        let encoded = data.to_string();
        assert!(!encoded.contains("private"));
        assert_eq!(data["gpu"]["vram_used_bytes"], 42);
        assert!(data["gpu"]["gpu_busy_percent"].is_null());
        assert_eq!(data["recent_traces"][0]["prompt_tokens"], 7);
        assert_eq!(data["profile_layers"][0]["upload"]["copy_ms"], 2);
        assert_eq!(percent_of(&json!(2), &json!(4)), Some(50.));
        assert_eq!(percent_of(&json!(2), &json!(0)), None);
        assert_eq!(percent_of(&json!(3), &json!(2)), None);
    }

    #[test]
    fn measured_layer_details_distinguish_missing_from_zero() {
        assert_eq!(scalar_text(&json!("Vulkan")), "Vulkan");
        assert_eq!(scalar_text(&Value::Null), "unavailable");
        assert_eq!(scalar_text(&json!(0)), "0");
        assert_eq!(scalar_text(&json!({"hidden": 1})), "unavailable");
        assert_eq!(cpu_fallback_label(&json!({"cpu_work": true})), "flagged");
        assert_eq!(cpu_fallback_label(&json!({"cpu_work": false})), "not flagged");
        assert_eq!(cpu_fallback_label(&json!({})), "unavailable");
        assert!(cache_layer_rows(&Value::Null).is_empty());
        assert!(cache_layer_rows(&json!({"cache_layers":[]})).is_empty());
        let profile = json!({"cache_layers":[[3,{"hits":0,"misses":2,"fill_bytes":null}],["bad",{}],[4,null]]});
        let rows = cache_layer_rows(&profile);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, 3);
        assert_eq!(scalar_text(&rows[0].1["hits"]), "0");
        assert_eq!(scalar_text(&rows[0].1["fill_bytes"]), "unavailable");

        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800., 570.))),
            ..Default::default()
        };
        let output = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| cache_layer_table(ui, &rows));
        });
        let text: Vec<_> = output
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                egui::Shape::Text(t) => Some(t.galley.text().to_owned()),
                _ => None,
            })
            .collect();
        assert!(text.iter().any(|s| s == "unavailable"));
        assert!(text.iter().any(|s| s == "0"));
        assert!(!text.iter().any(|s| s == "null"));
    }

    #[test]
    fn load_profile_identity_guards_panel_and_export() {
        let profile = json!({"id":7,"total_ms":123,"layers":[{"ms":5}]});
        let matching = json!({"active":{"load_id":7}});
        let switched = json!({"active":{"load_id":8}});
        let unloaded = json!({"active":null});
        assert!(matching_profile(&matching, &profile).is_some());
        assert!(matching_profile(&switched, &profile).is_none());
        assert!(matching_profile(&unloaded, &profile).is_none());
        assert!(matching_profile(&json!({"active":{}}), &profile).is_none());
        assert!(matching_profile(&matching, &json!({"id":"7"})).is_none());
        assert!(matching_profile(&json!({"active":{"load_id":7}}), &Value::Null).is_none());
        let exported = private_diagnostics(&matching, &profile, &[]);
        assert_eq!(exported["profile"]["total_ms"], 123);
        for status in [&switched, &unloaded] {
            let exported = private_diagnostics(status, &profile, &[]);
            assert!(exported["profile"].as_object().unwrap().is_empty());
            assert!(exported["profile_layers"].as_array().unwrap().is_empty());
        }

        for (status, expected_header) in [(&matching, true), (&switched, false), (&unloaded, false)] {
            let ctx = egui::Context::default();
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1180., 780.))),
                ..Default::default()
            };
            let output = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| utilization(ui, status, &profile));
            });
            let visible = output
                .shapes
                .iter()
                .any(|s| matches!(&s.shape, egui::Shape::Text(t) if t.galley.text().contains("Load profile")));
            assert_eq!(visible, expected_header);
        }
        // An early profile response remains usable when the matching status arrives later.
        assert!(matching_profile(&switched, &profile).is_none());
        assert!(matching_profile(&matching, &profile).is_some());
    }

    #[test]
    fn status_samples_do_not_invent_unavailable_measurements() {
        let mut history = History::default();
        history.replace(json!({"rows":[trace(0)]}));
        history.sample_status(&json!({
            "active":{"id":"fixture","pager_used_pages":3,"kv_pages":10},
            "gpu":{"core_available":false,"gpu_busy_percent":0,"vram_used_bytes":123},
            "telemetry":{"history":{"cached_tokens":20,"cache_prompt_tokens":100}}
        }));
        let sample = history.samples.back().unwrap();
        assert_eq!(sample[0], None);
        assert_eq!(sample[1], Some(123.));
        assert_eq!(sample[2], Some(3.));
        assert_eq!(sample[3], Some(100.));
        assert_eq!(sample[4], Some(40.));
        assert_eq!(sample[5], Some(20.));
        history.sample_status(&json!({"active":{"id":"other"}}));
        let other = history.samples.back().unwrap();
        assert_eq!((other[3], other[4], other[5]), (None, None, None));
    }

    #[test]
    fn paged_history_appends_and_keeps_selection() {
        let mut history = History::default();
        history.replace(json!({"after": null, "has_more": true, "rows": [trace(0)]}));
        history.pin(txt(&trace(0)["id"]));
        history.replace(json!({"after": txt(&trace(0)["id"]), "has_more": false, "rows": [trace(1)]}));
        assert_eq!(history.rows.len(), 2);
        assert_eq!(history.pins.len(), 1);
        assert!(history.next_request().contains("limit=500"));
        let mut values = [5., 1., 3., 2., 4.];
        assert_eq!(percentile(&mut values, 50), Some(3.));
        assert_eq!(percentile(&mut values, 90), Some(5.));
        assert_eq!(percentile(&mut [], 90), None);
    }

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
