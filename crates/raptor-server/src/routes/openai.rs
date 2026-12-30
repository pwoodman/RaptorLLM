//! OpenAI-compatible chat / text completions and embeddings.
use crate::*;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use raptor_engine::{FinishReason, GenRequest, SamplerParams, ThinkingCfg};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

#[path = "numbered_tool.rs"]
mod numbered_tool;

#[derive(Debug, Deserialize)]
pub(crate) struct ChatReq {
    pub(crate) model: String,
    pub(crate) messages: Vec<Value>,
    #[serde(default)]
    pub(crate) stream: bool,
    pub(crate) max_tokens: Option<usize>,
    /// OpenAI's newer name for `max_tokens` (takes precedence).
    pub(crate) max_completion_tokens: Option<usize>,
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) top_k: Option<usize>,
    pub(crate) min_p: Option<f32>,
    pub(crate) repeat_penalty: Option<f32>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) frequency_penalty: Option<f32>,
    /// A single string or a list of strings.
    #[serde(default, deserialize_with = "de_stop")]
    pub(crate) stop: Vec<String>,
    pub(crate) stream_options: Option<Value>,
    pub(crate) reasoning_max_tokens: Option<usize>,
    /// Require room for the complete input and bound output to the remaining window.
    #[serde(default)]
    pub(crate) protect_context: bool,
    pub(crate) chat_template_kwargs: Option<Value>,
    /// `xhigh` / `high` / `low` / `off` for templates with a reasoning-effort switch (Qwen4); `off` also turns thinking off.
    pub(crate) reasoning_effort: Option<String>,
    pub(crate) response_format: Option<Value>,
    #[serde(default)]
    pub(crate) tools: Vec<Value>,
    pub(crate) tool_choice: Option<Value>,
    /// Makes sampled output reproducible (OpenAI `seed`).
    pub(crate) seed: Option<i64>,
    /// Number of completions to return (non-streaming only).
    pub(crate) n: Option<usize>,
    /// Return per-token log-probabilities (non-streaming only).
    #[serde(default)]
    pub(crate) logprobs: bool,
    pub(crate) top_logprobs: Option<usize>,
    pub(crate) timeout_ms: Option<u64>,
}

pub(super) struct CancelOnDrop(pub(super) raptor_engine::RequestControl);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

pub(super) fn request_deadline(timeout_ms: Option<u64>) -> Result<Option<Instant>, &'static str> {
    timeout_ms
        .map(|ms| {
            Instant::now()
                .checked_add(std::time::Duration::from_millis(ms))
                .ok_or("timeout_ms is too large")
        })
        .transpose()
}

fn generation_error(status: StatusCode, message: &str, code: &str) -> Response {
    (status, Json(json!({"error": {"message": message, "type": code, "code": code}}))).into_response()
}

async fn wait_for_interruption(control: &raptor_engine::RequestControl) -> raptor_engine::EngineError {
    loop {
        if let Err(error) = control.check() {
            return error;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

async fn controlled<F: std::future::Future>(
    control: &raptor_engine::RequestControl,
    future: F,
) -> Result<F::Output, raptor_engine::EngineError> {
    tokio::select! {
        biased;
        error = wait_for_interruption(control) => Err(error),
        value = future => Ok(value),
    }
}

fn interrupted_response(trace: &crate::telemetry::Trace, error: raptor_engine::EngineError) -> Response {
    let (status, code) = match error {
        raptor_engine::EngineError::Timeout => (StatusCode::REQUEST_TIMEOUT, "timeout"),
        _ => (StatusCode::CONFLICT, "cancelled"),
    };
    trace.terminate(code);
    generation_error(status, &error.to_string(), code)
}

/// Maps a request seed to the sampler's (0 = random).
pub(crate) fn sampler_seed(seed: Option<i64>) -> u64 {
    seed.map(|s| (s as u64).max(1)).unwrap_or(0)
}

/// True when any message carries an image or audio part (OpenAI `image_url` / `input_image` / `input_audio`,
/// Anthropic `image`).
pub(crate) fn has_image_parts(messages: &[Value]) -> bool {
    fn any_image(content: &Value) -> bool {
        content.as_array().is_some_and(|parts| {
            parts
                .iter()
                .any(|p| crate::vision::is_image_part(p) || crate::vision::is_audio_part(p) || p.get("content").is_some_and(any_image))
        })
    }
    messages.iter().any(|m| m.get("content").is_some_and(any_image))
}

pub(crate) const IMAGE_UNSUPPORTED: &str =
    "this model takes no image or audio input: images need Qwen3-VL, Qwen4, Gemma 3 or Gemma 4 with its mmproj in the same folder (audio: Gemma 4 E2B, E4B or 12B); remove those parts or use a bridged model";

pub(crate) fn def_max_tok() -> usize {
    256
}

/// Error response in the OpenAI shape, `{"error": {"message", "type", "code"}}` (SDKs read
/// `error.message`).
pub(crate) fn oai_error(status: StatusCode, message: impl std::fmt::Display) -> Response {
    let ty = match status.as_u16() {
        401 | 403 => "authentication_error",
        404 => "not_found_error",
        429 => "rate_limit_error",
        400..=499 => "invalid_request_error",
        _ => "server_error",
    };
    (
        status,
        Json(json!({ "error": { "message": message.to_string(), "type": ty, "code": null } })),
    )
        .into_response()
}

pub(crate) fn de_stop<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Stop {
        One(String),
        Many(Vec<String>),
        None(()),
    }
    Ok(match Stop::deserialize(d)? {
        Stop::One(s) => vec![s],
        Stop::Many(v) => v,
        Stop::None(()) => Vec::new(),
    })
}

pub(crate) fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub(crate) fn build_sampler(st: &AppState, model_id: &str, req: &ChatReq) -> SamplerParams {
    let p = &st.presets;
    let f = |k: &str, d: f32| p.get(model_id, k).and_then(|s| s.parse().ok()).unwrap_or(d);
    SamplerParams {
        min_p: req.min_p.unwrap_or_else(|| f("min-p", 0.0)),
        repeat_penalty: req.repeat_penalty.unwrap_or_else(|| f("repeat-penalty", 1.0)),
        presence_penalty: req.presence_penalty.unwrap_or_else(|| f("presence-penalty", 0.0)),
        frequency_penalty: req.frequency_penalty.unwrap_or_else(|| f("frequency-penalty", 0.0)),
        seed: sampler_seed(req.seed),
        ..preset_sampler(st, model_id, req.temperature, req.top_p, req.top_k)
    }
}

/// Sampler settings from the model's preset, with the request's temperature / top_p / top_k on
/// top (shared by the OpenAI and Anthropic routes).
pub(crate) fn preset_sampler(
    st: &AppState,
    model_id: &str,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
) -> SamplerParams {
    let p = &st.presets;
    let f = |k: &str, d: f32| p.get(model_id, k).and_then(|s| s.parse().ok()).unwrap_or(d);
    let u = |k: &str, d: usize| p.get(model_id, k).and_then(|s| s.parse().ok()).unwrap_or(d);
    SamplerParams {
        temperature: temperature.unwrap_or_else(|| f("temp", 0.7)),
        top_p: top_p.unwrap_or_else(|| f("top-p", 0.95)),
        top_k: top_k.unwrap_or_else(|| u("top-k", 40)),
        min_p: f("min-p", 0.0),
        repeat_penalty: f("repeat-penalty", 1.0),
        presence_penalty: f("presence-penalty", 0.0),
        frequency_penalty: f("frequency-penalty", 0.0),
        ..Default::default()
    }
}

/// Request body for an upstream OpenAI-compatible server (llama-server bridge, fleet): every
/// field raptor understands is forwarded (they used to be dropped except model / messages /
/// max_tokens). Always non-streaming upstream; `upstream_chat_response` re-streams for clients
/// that asked for SSE.
pub(crate) fn upstream_chat_body(req: &ChatReq, model: &str) -> Value {
    upstream_chat_body_with(req, model, false)
}

/// As `upstream_chat_body`, optionally asking the upstream to stream (SSE) so tokens are relayed live.
pub(crate) fn upstream_chat_body_with(req: &ChatReq, model: &str, stream: bool) -> Value {
    let mut b = json!({ "model": model, "messages": req.messages, "stream": stream });
    let o = b.as_object_mut().unwrap();
    let mut put = |k: &str, v: Value| {
        if !v.is_null() {
            o.insert(k.to_string(), v);
        }
    };
    put("max_tokens", json!(req.max_completion_tokens.or(req.max_tokens)));
    put("temperature", json!(req.temperature));
    put("top_p", json!(req.top_p));
    put("top_k", json!(req.top_k));
    put("seed", json!(req.seed));
    put("n", json!(req.n));
    if stream {
        put("stream_options", json!(req.stream_options));
    }
    if req.logprobs {
        put("logprobs", json!(true));
        put("top_logprobs", json!(req.top_logprobs));
    }
    put("min_p", json!(req.min_p));
    put("repeat_penalty", json!(req.repeat_penalty));
    put("presence_penalty", json!(req.presence_penalty));
    put("frequency_penalty", json!(req.frequency_penalty));
    if !req.stop.is_empty() {
        put("stop", json!(req.stop));
    }
    if !req.tools.is_empty() {
        put("tools", json!(req.tools));
    }
    put("tool_choice", json!(req.tool_choice));
    put("response_format", json!(req.response_format));
    put("chat_template_kwargs", json!(req.chat_template_kwargs));
    put("reasoning_effort", json!(req.reasoning_effort));
    put("reasoning_max_tokens", json!(req.reasoning_max_tokens));
    b
}

fn include_usage_requested(req: &ChatReq) -> bool {
    req.stream_options
        .as_ref()
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

/// Relays an upstream non-streaming chat completion: as JSON (with a JSON content type; it went
/// out as application/octet-stream before), or, when the client asked for `stream: true`, as an
/// SSE stream with the same content (one delta chunk, the finish chunk, usage if requested,
/// [DONE]) so streaming clients get the protocol they expect.
pub(crate) fn upstream_chat_response(code: u16, body: Vec<u8>, stream: bool, include_usage: bool) -> Response {
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY);
    let parsed = serde_json::from_slice::<Value>(&body).ok();
    let (true, true, Some(v)) = (stream, status.is_success(), parsed) else {
        return (status, [(axum::http::header::CONTENT_TYPE, "application/json")], body).into_response();
    };
    let id = v
        .get("id")
        .cloned()
        .unwrap_or_else(|| json!(format!("chatcmpl-{}", Uuid::new_v4())));
    let model = v.get("model").cloned().unwrap_or(Value::Null);
    let created = v.get("created").cloned().unwrap_or_else(|| json!(unix_now()));
    let choice = v.pointer("/choices/0").cloned().unwrap_or(Value::Null);
    let msg = choice.get("message").cloned().unwrap_or_else(|| json!({}));
    let mut delta = json!({ "role": "assistant" });
    for k in ["content", "reasoning_content"] {
        if let Some(x) = msg.get(k).filter(|x| !x.is_null()) {
            delta[k] = x.clone();
        }
    }
    if let Some(Value::Array(calls)) = msg.get("tool_calls") {
        let calls: Vec<Value> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut c = c.clone();
                c["index"] = json!(i);
                c
            })
            .collect();
        delta["tool_calls"] = json!(calls);
    }
    let chunk = |delta: Value, fr: Value| {
        json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{ "index": 0, "delta": delta, "finish_reason": fr }] })
        .to_string()
    };
    let mut events = vec![
        chunk(delta, Value::Null),
        chunk(json!({}), choice.get("finish_reason").cloned().unwrap_or(json!("stop"))),
    ];
    if include_usage {
        if let Some(u) = v.get("usage") {
            events.push(
                json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": u })
                    .to_string(),
            );
        }
    }
    events.push("[DONE]".to_string());
    let stream = tokio_stream::iter(events.into_iter().map(|e| Ok::<_, Infallible>(Event::default().data(e))));
    Sse::new(stream).into_response()
}

fn thinking_settings(req: &ChatReq, default_on: bool) -> (Option<String>, bool) {
    let effort = req
        .reasoning_effort
        .clone()
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|v| v.get("reasoning_effort"))
                .and_then(|v| v.as_str())
                .map(str::to_string)
        })
        .map(|e| if e == "none" { "off".to_string() } else { e })
        .filter(|e| matches!(e.as_str(), "xhigh" | "high" | "medium" | "low" | "off"));
    let enable_thinking = effort.as_deref() != Some("off")
        && req
            .chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("enable_thinking"))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| effort.is_some() || default_on);
    (effort, enable_thinking)
}

/// Use the same text template and tokenizer as native chat without loading GPU weights.
pub(crate) async fn estimate_chat(State(st): State<Arc<AppState>>, Json(req): Json<ChatReq>) -> Response {
    let Some(entry) = st.find_model(&req.model) else {
        return oai_error(StatusCode::NOT_FOUND, "Unknown model");
    };
    if st.engine_kind(&entry) != "native-vulkan"
        || !req.tools.is_empty()
        || req.tool_choice.is_some()
        || req.messages.iter().any(|m| !m["content"].is_string())
    {
        return oai_error(StatusCode::BAD_REQUEST, "Estimates require native text chat without tools");
    }
    let loaded = st.resident(&entry.id).await;
    let context = if loaded {
        st.max_ctx_of(&entry.id)
    } else {
        st.requested_context(&entry)
    };
    let vision = st.vision_mmproj(&entry).is_some();
    let sampler = build_sampler(&st, &entry.id, &req);
    let result = tokio::task::spawn_blocking(move || {
        let tok = cached_tokenizer(entry.path)?;
        let (fam, jinja) = resolve_for(&tok);
        let dialect =
            tools::ToolDialect::from_template(tok.chat_template()).unwrap_or_else(|| tools::ToolDialect::for_model(fam, &entry.arch));
        let msgs = tools::openai_to_chat(&req.messages, &[], dialect);
        let (effort, thinking) = thinking_settings(&req, jinja.as_ref().is_none_or(|t| t.thinks_by_default()));
        let json_mode = matches!(
            req.response_format.as_ref().and_then(|v| v["type"].as_str()),
            Some("json_object" | "json_schema")
        );
        let thinking = thinking || (tools::always_thinks(&entry.arch) && !json_mode);
        let mut prompt = raptor_tok::template::render_resolved_effort(fam, jinja.as_deref(), &msgs, true, thinking, effort.as_deref());
        prompt = crate::vision::splice_tool_tags(&prompt);
        if vision {
            prompt = crate::vision::splice_markers(&prompt, &entry.arch);
        }
        if thinking
            && !json_mode
            && fam == raptor_tok::TemplateFamily::ChatMl
            && raptor_tok::template::opens_think_on_request(tok.chat_template())
        {
            prompt.push_str("<think>\n");
        }
        let tokens = tok.encode(&prompt, true, true).len().max(1);
        let template = tok.chat_template().unwrap_or_default();
        Some(json!({
            "tokens": tokens, "context": context, "loaded": loaded,
            "budget": raptor_tok::ThinkingGovernor::for_model(&tok, &[], 1).is_some(),
            "effort": template.contains("reasoning_effort"),
            "always": tools::always_thinks(&entry.arch),
            "sampling": {
                "temperature": sampler.temperature, "top_k": sampler.top_k, "top_p": sampler.top_p,
                "min_p": sampler.min_p, "repeat_penalty": sampler.repeat_penalty,
                "frequency_penalty": sampler.frequency_penalty, "presence_penalty": sampler.presence_penalty
            }
        }))
    })
    .await;
    match result {
        Ok(Some(value)) => Json(value).into_response(),
        _ => oai_error(StatusCode::BAD_REQUEST, "Cannot read this model's tokenizer"),
    }
}

fn protected_limit(context: usize, tokens: usize, requested: usize) -> Result<usize, String> {
    let available = context.saturating_sub(tokens);
    if available == 0 || requested == 0 {
        return Err(format!("The prompt uses {tokens} tokens in a {context}-token window. Shorten the chat or increase the context and leave space for a reply."));
    }
    Ok(requested.min(available))
}

pub(crate) async fn chat_completions(
    State(st): State<Arc<AppState>>,
    axum::Extension(trace): axum::Extension<crate::telemetry::Trace>,
    control: Option<axum::Extension<raptor_engine::RequestControl>>,
    headers: HeaderMap,
    Json(mut req): Json<ChatReq>,
) -> Response {
    let deadline = match request_deadline(req.timeout_ms) {
        Ok(deadline) => deadline,
        Err(e) => return oai_error(StatusCode::BAD_REQUEST, e),
    };
    let control = control.map(|axum::Extension(c)| c).unwrap_or_default().with_deadline(deadline);
    let guard = CancelOnDrop(control.clone());
    trace.request(&req.model, req.stream, req.temperature, req.seed);
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    // Attached documents (PDF, DOCX, text) become text parts, for every model and route.
    let images_ok = crate::documents::takes_images(&st, &req.model);
    if let Err(e) = crate::documents::expand_documents_async(&mut req.messages, images_ok).await {
        return oai_error(StatusCode::BAD_REQUEST, e);
    }
    if headers.get("x-raptor-tier").and_then(|v| v.to_str().ok()) == Some("fleet") || req.model.starts_with("fleet:") {
        let Ok(body) = serde_json::to_vec(&upstream_chat_body(&req, req.model.trim_start_matches("fleet:"))) else {
            return oai_error(StatusCode::BAD_REQUEST, "failed to serialize request");
        };
        let result = match controlled(&control, st.mergen.forward_json("/v1/chat/completions", &body)).await {
            Ok(result) => result,
            Err(e) => return interrupted_response(&trace, e),
        };
        return match result {
            Ok((code, b)) => {
                trace.upstream(&b);
                upstream_chat_response(code, b, req.stream, include_usage_requested(&req))
            }
            Err(e) => oai_error(StatusCode::BAD_GATEWAY, e),
        };
    }

    let Some(entry) = st.find_model(&req.model) else {
        return oai_error(StatusCode::NOT_FOUND, format!("unknown model {}", req.model));
    };
    trace.model(&entry);

    if st.engine_kind(&entry) != "native-vulkan" {
        trace.bridge_params(&st, &req, &entry.id);
        let bridge = match controlled(&control, st.ensure_bridge(&entry)).await {
            Ok(result) => result,
            Err(e) => return interrupted_response(&trace, e),
        };
        return match bridge {
            Ok(addr) => {
                let model_use = st.governor.lock().await.track_request(&entry.id);
                trace.ready(None);
                let Ok(body) = serde_json::to_vec(&upstream_chat_body_with(&req, &entry.id, req.stream)) else {
                    return oai_error(StatusCode::BAD_REQUEST, "failed to serialize request");
                };
                if req.stream {
                    // Relay llama-server's own SSE as it is generated (token by token) instead of
                    // waiting for the whole reply and replaying it.
                    let result = match controlled(
                        &control,
                        raptor_federation::bridges::http_post_stream(&addr, "/v1/chat/completions", "application/json", &body, &[]),
                    )
                    .await
                    {
                        Ok(result) => result,
                        Err(e) => return interrupted_response(&trace, e),
                    };
                    return match result {
                        Ok(r) if (200..300).contains(&r.status) => {
                            let (out_tx, out_rx) = mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(32);
                            tokio::spawn(async move {
                                let _guard = guard;
                                let _keep_alive = model_use;
                                let mut incoming = r.body;
                                let mut pending = Vec::new();
                                loop {
                                    let item = tokio::select! {
                                        biased;
                                        error = wait_for_interruption(&control) => {
                                            let code = if matches!(error, raptor_engine::EngineError::Timeout) { "timeout" } else { "cancelled" };
                                            trace.terminate(code);
                                            let frame = format!("\ndata: {}\n\ndata: [DONE]\n\n", json!({"error":{"type":code,"code":code,"message":error.to_string()}}));
                                            let _ = out_tx.send(Ok(axum::body::Bytes::from(frame))).await;
                                            break;
                                        }
                                        _ = out_tx.closed() => {
                                            trace.terminate("cancelled");
                                            break;
                                        }
                                        item = incoming.recv() => item,
                                    };
                                    match item {
                                        Some(Ok(bytes)) => {
                                            pending.extend_from_slice(&bytes);
                                            if pending.len() > 8 * 1024 * 1024 {
                                                trace.error();
                                                let _ = out_tx.send(Err(std::io::Error::other("upstream SSE line too large"))).await;
                                                break;
                                            }
                                            while let Some(end) = pending.iter().position(|&b| b == b'\n') {
                                                let line: Vec<u8> = pending.drain(..=end).collect();
                                                if let Some(data) = line.strip_prefix(b"data:") {
                                                    trace.upstream(data.strip_suffix(b"\n").unwrap_or(data));
                                                }
                                                match controlled(&control, out_tx.send(Ok(axum::body::Bytes::from(line)))).await {
                                                    Ok(Ok(())) => {}
                                                    Ok(Err(_)) => return,
                                                    Err(error) => {
                                                        let code = if matches!(error, raptor_engine::EngineError::Timeout) {
                                                            "timeout"
                                                        } else {
                                                            "cancelled"
                                                        };
                                                        trace.terminate(code);
                                                        let frame = format!(
                                                            "\ndata: {}\n\ndata: [DONE]\n\n",
                                                            json!({"error":{"type":code,"code":code,"message":error.to_string()}})
                                                        );
                                                        let _ = out_tx.send(Ok(axum::body::Bytes::from(frame))).await;
                                                        return;
                                                    }
                                                }
                                            }
                                        }
                                        Some(Err(error)) => {
                                            trace.error();
                                            let _ = out_tx.send(Err(std::io::Error::other(error))).await;
                                            break;
                                        }
                                        None => {
                                            if !pending.is_empty() {
                                                let _ = out_tx.send(Ok(axum::body::Bytes::from(pending))).await;
                                            }
                                            break;
                                        }
                                    }
                                }
                            });
                            Response::builder()
                                .status(StatusCode::OK)
                                .header(axum::http::header::CONTENT_TYPE, "text/event-stream")
                                .header(axum::http::header::CACHE_CONTROL, "no-cache")
                                .body(axum::body::Body::from_stream(ReceiverStream::new(out_rx)))
                                .unwrap_or_else(|e| oai_error(StatusCode::INTERNAL_SERVER_ERROR, e))
                        }
                        Ok(mut r) => {
                            let mut err = Vec::new();
                            loop {
                                match controlled(&control, r.body.recv()).await {
                                    Ok(Some(Ok(part))) => err.extend(part),
                                    Ok(_) => break,
                                    Err(e) => return interrupted_response(&trace, e),
                                }
                            }
                            upstream_chat_response(r.status, err, false, false)
                        }
                        Err(e) => oai_error(StatusCode::BAD_GATEWAY, e),
                    };
                }
                let result = match controlled(
                    &control,
                    raptor_federation::bridges::http_request(&addr, "POST", "/v1/chat/completions", "application/json", &body),
                )
                .await
                {
                    Ok(result) => result,
                    Err(e) => return interrupted_response(&trace, e),
                };
                match result {
                    Ok((code, b)) => {
                        trace.upstream(&b);
                        upstream_chat_response(code, b, req.stream, include_usage_requested(&req))
                    }
                    Err(e) => oai_error(StatusCode::BAD_GATEWAY, e),
                }
            }
            Err(e) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
    }

    // Request checks first: an invalid request must not load (and so swap out) a model before its 400.
    let n_choices = req.n.unwrap_or(1);
    if n_choices == 0 || n_choices > 16 {
        return oai_error(StatusCode::BAD_REQUEST, "n must be between 1 and 16");
    }
    if n_choices > 1 && req.stream {
        return oai_error(StatusCode::BAD_REQUEST, "n > 1 is not supported together with stream");
    }

    let top_lp = req.top_logprobs.unwrap_or(0);
    if top_lp > 20 {
        return oai_error(StatusCode::BAD_REQUEST, "top_logprobs must be at most 20");
    }
    let logprobs = req.logprobs.then_some(top_lp);
    if let Err(e) = crate::tools::check_stop_sequences(&req.stop) {
        return oai_error(StatusCode::BAD_REQUEST, e);
    }
    let (fam, multi_slot) = match st.ensure_native(&entry).await {
        Ok(m) => m,
        Err(e) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    };

    trace.ready(st.active_profile(|p| p.load_id));
    let images = if has_image_parts(&req.messages) {
        match st.prepare_images(&entry, &req.messages, false).await {
            Ok(v) => v,
            Err((code, msg)) => return oai_error(code, msg),
        }
    } else {
        Vec::new()
    };

    let json_mode = req
        .response_format
        .as_ref()
        .and_then(|v| v.get("type"))
        .and_then(|v| v.as_str())
        .map(|t| t == "json_object" || t == "json_schema")
        .unwrap_or(false);
    // `response_format: {"type": "json_schema", "json_schema": {"schema": {...}}}` constrains the
    // output to the schema; a schema the compiler cannot express is a 400, not silently ignored.
    let json_schema = match req
        .response_format
        .as_ref()
        .filter(|v| v.get("type").and_then(|t| t.as_str()) == Some("json_schema"))
    {
        Some(rf) => match rf.pointer("/json_schema/schema") {
            Some(schema) => {
                // Compiling a schema (NFA -> DFA) is CPU work: off the async workers. The compiled DFA is cached, so
                // the engine's own compile for this request is a lookup.
                let schema = Arc::new(schema.clone());
                let s2 = Arc::clone(&schema);
                match tokio::task::spawn_blocking(move || raptor_tok::SchemaGrammar::new(&s2).map(|_| ())).await {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => return oai_error(StatusCode::BAD_REQUEST, format!("unsupported json_schema: {e}")),
                    Err(e) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
                }
                Some(schema)
            }
            None => {
                return oai_error(
                    StatusCode::BAD_REQUEST,
                    "response_format json_schema needs a json_schema.schema object",
                )
            }
        },
        None => None,
    };
    let sampler = build_sampler(&st, &entry.id, &req);
    let id = format!("chatcmpl-{}", Uuid::new_v4());
    let created = unix_now();
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let model_id = entry.id.clone();
    let tool_choice = tools::ToolChoice::parse(req.tool_choice.as_ref());
    let tool_defs = tool_choice.filter(tools::extract_openai_tools(&req.tools));
    let has_tools = !tool_defs.is_empty();
    let dialect = st.tool_dialect_for(&entry.id, fam, &entry.arch);
    let mut chat_msgs = tools::openai_to_chat(&req.messages, &tool_defs, dialect);
    tool_choice.instruct(&mut chat_msgs);

    let (effort, enable_thinking) = thinking_settings(&req, st.thinks_by_default(&entry.id));
    // A forced call is enforced by prefilling the reply with the open call, which only works when the reply starts
    // with the answer: a template that opens `<think>` on request (Qwen3.5) renders in non-thinking mode instead.
    let think_on_request = fam == raptor_tok::TemplateFamily::ChatMl && st.template_opens_think(&model_id);
    let forced_call = has_tools && tool_choice.prefill_for(dialect).is_some();
    let enable_thinking = enable_thinking && !(forced_call && think_on_request) || (tools::always_thinks(&entry.arch) && !json_mode);
    let mut prompt = st.render_prompt_effort(&entry.id, fam, &chat_msgs, enable_thinking, effort.as_deref());
    prompt = crate::vision::splice_tool_tags(&prompt);
    let vision_model = !images.is_empty() || st.vision_mmproj(&entry).is_some();
    // Image markers counted as placeholders (one per image part), before they become marker text: a client's literal
    // "<|image_pad|>" is fenced text, not a marker, and must not fail the count.
    let n_image_markers = prompt
        .chars()
        .filter(|&c| c == crate::vision::IMAGE_PLACEHOLDER || c == crate::vision::AUDIO_PLACEHOLDER)
        .count();
    if vision_model {
        prompt = crate::vision::splice_markers(&prompt, &entry.arch);
    }
    // A template that only thinks when asked (Qwen3.5) gets its reasoning block opened whenever thinking is on,
    // which is the default, as the model's own template would. Structured output (json_mode) answers directly.
    let think_opened = enable_thinking && !json_mode && think_on_request;
    if think_opened {
        prompt.push_str("<think>\n");
    }
    // A model's own Jinja template may already end the prompt inside an open `<think>` (DeepSeek-R1 distills).
    // A template that ends the prompt inside an open reasoning block: `<think>` (DeepSeek-R1 distills) or
    // Gemma 4's `<|channel>thought` (after a tool result with thinking on).
    let jinja_opened = fam == raptor_tok::TemplateFamily::Jinja
        && (prompt.trim_end().ends_with("<think>") || prompt.trim_end().ends_with("<|channel>thought"));
    let started_in_think = (fam == raptor_tok::TemplateFamily::Xing && enable_thinking) || think_opened || jinja_opened;
    // Muse Glimmer & OpenAI Harmony (gpt-oss): the reply is a series of addressed/channel messages; a prompt ending in `<|message|>` already opened one.
    let harmony_opened = (dialect == tools::ToolDialect::Harmony).then(|| prompt.trim_end().ends_with("<|message|>"));
    // Forced tool_choice: prefill the reply with the open call when it starts with the answer.
    let call_prefix = if has_tools && !started_in_think {
        tool_choice.prefill_reply(dialect, &mut prompt)
    } else {
        String::new()
    };
    let muse_opened = (dialect == tools::ToolDialect::Atem).then(|| prompt.trim_end().ends_with("<|message|>"));
    // When a forced named Hermes tool has `strict: true`, constrain the arguments JSON with SchemaGrammar.
    let strict_schema = if !call_prefix.is_empty() && json_schema.is_none() {
        tools::strict_forced_schema(dialect, &tool_choice, &tool_defs)
    } else {
        None
    };
    let (json_mode, json_schema) = match strict_schema {
        Some(s) => (true, Some(s)),
        None => (json_mode, json_schema),
    };
    prompt.push_str(&call_prefix);
    let internal_stop = tools::forced_call_stop(dialect, &call_prefix, &req.stop);
    // From here on the prefill is reply text: it is prepended to the generated text before parsing.
    let call_prefix = tools::prefill_text(&call_prefix);
    if vision_model && n_image_markers != images.len() {
        return oai_error(
            StatusCode::BAD_REQUEST,
            "the number of media markers does not match the number of images and audio clips",
        );
    }
    let mut limit = req.max_completion_tokens.or(req.max_tokens).unwrap_or(usize::MAX);
    if req.protect_context {
        let Some(tokens) = st.input_count(&entry, prompt.clone(), true).await else {
            return oai_error(StatusCode::BAD_REQUEST, "Cannot check the prompt size for this model");
        };
        let extra: usize = images.iter().map(|i| i.main.len().saturating_sub(1)).sum();
        limit = match protected_limit(st.max_ctx_of(&entry.id), tokens.max(1).saturating_add(extra), limit) {
            Ok(n) => n,
            Err(e) => return oai_error(StatusCode::BAD_REQUEST, e),
        };
    }
    let mut budget = req.reasoning_max_tokens.filter(|&n| n > 0);
    if req.protect_context {
        // Leave space for the closing tag and an answer even when the loaded window shrank.
        budget = budget.map(|n| n.min((limit / 4 * 3).min(limit.saturating_sub(12)).max(1)));
    }
    trace.reasoning(effort.as_deref(), budget);
    let greq = GenRequest {
        control,
        prompt: prompt.into(),
        parse_special: true,
        // No limit given: generate until EOS or the context window is full (as llama-server and
        // OpenAI do). A fixed default cut replies off mid-answer, and thinking models often spent
        // it all on reasoning and returned empty content.
        max_tokens: limit,
        sampler,
        stop: {
            let mut stop = req.stop;
            stop.extend(internal_stop.map(str::to_string));
            stop
        },
        json_mode,
        json_schema,
        logprobs,
        thinking: budget.map(|m| ThinkingCfg { max_tokens: m }),
        images,
        numbered_lookup_sources: if std::env::var("RAPTOR_NUMBERED_LOOKUP").as_deref() == Ok("1") {
            numbered_tool::sources(&req.messages)
        } else {
            Vec::new()
        },
    };
    trace.params(&greq, st.max_ctx_of(&entry.id));

    if req.stream {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(1024);
        let (tok_tx, mut tok_rx) = mpsc::channel::<String>(batch::TOKEN_CHANNEL_CAP);
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let (lp_tx, mut lp_rx) = mpsc::unbounded_channel::<raptor_engine::TokenLogprob>();
        let want_lp = logprobs.is_some();
        st.batcher.submit_traced(
            Arc::clone(&st),
            batch::BatchJob {
                model_id: model_id.clone(),
                greq,
                token_tx: Some(tok_tx),
                lp_tx: want_lp.then_some(lp_tx),
                done_tx,
            },
            Some(trace.clone()),
        );
        tokio::spawn(async move {
            let _guard = guard;
            // Reasoning and text stream live. With tools, text stops streaming where a
            // `<tool_call>` tag starts (a possible tag start is held back); the calls are parsed
            // from the full text at the end.
            let mut splitter = match (muse_opened, harmony_opened) {
                (Some(opened), _) => reasoning::StreamReasoningSplitter::new_muse(opened),
                (_, Some(opened)) => reasoning::StreamReasoningSplitter::new_harmony(opened),
                (None, None) => reasoning::StreamReasoningSplitter::new(started_in_think),
            };
            let mut gate = if call_prefix.is_empty() {
                tools::ToolCallGate::new(has_tools, dialect)
            } else {
                tools::ToolCallGate::in_call()
            };
            loop {
                let piece = tokio::select! {
                    p = tok_rx.recv() => match p { Some(p) => p, None => break },
                    _ = tx.closed() => { trace.terminate("cancelled"); return; },
                };
                // Log-probabilities of the tokens decoded so far ride in their own chunk, ahead of
                // the text they belong to (a token's text can be held back by the stop filter).
                let mut lps = Vec::new();
                while let Ok(l) = lp_rx.try_recv() {
                    lps.push(l);
                }
                if !lps.is_empty()
                    && tx
                        .send(Ok(Event::default().data(logprob_chunk(&id, created, &model_id, &lps))))
                        .await
                        .is_err()
                {
                    return;
                }
                let (r_delta, c_delta) = splitter.push(&piece);
                let c_delta = gate.push(&c_delta);
                if !r_delta.is_empty() {
                    let chunk = delta_chunk(&id, created, &model_id, true, &r_delta);
                    if tx.send(Ok(Event::default().data(chunk))).await.is_err() {
                        return;
                    }
                }
                if !c_delta.is_empty() {
                    let chunk = delta_chunk(&id, created, &model_id, false, &c_delta);
                    if tx.send(Ok(Event::default().data(chunk))).await.is_err() {
                        return;
                    }
                }
            }
            let mut lps = Vec::new();
            while let Ok(l) = lp_rx.try_recv() {
                lps.push(l);
            }
            let (r_tail, c_tail) = splitter.flush();
            let mut c_tail = gate.push(&c_tail);
            c_tail.push_str(&gate.flush());
            if !r_tail.is_empty() {
                let chunk = delta_chunk(&id, created, &model_id, true, &r_tail);
                let _ = tx.send(Ok(Event::default().data(chunk))).await;
            }
            if !c_tail.is_empty() {
                let chunk = delta_chunk(&id, created, &model_id, false, &c_tail);
                let _ = tx.send(Ok(Event::default().data(chunk))).await;
            }
            // Watch the client while waiting: returning drops `done_rx`, which the batcher sees as
            // a cancelled request.
            let done = tokio::select! {
                d = done_rx => d,
                _ = tx.closed() => { trace.terminate("cancelled"); return; },
            };
            if let Ok(Ok(gr)) = &done {
                if gr.finish_reason == FinishReason::Cancelled {
                    trace.finish(std::slice::from_ref(gr), "cancelled");
                    // Cancelled while the client is still connected (its token channel overflowed
                    // or the server is shutting down): do not present a cut-off reply as complete.
                    let err = json!({ "error": { "message": "generation was cancelled before it finished", "type": "server_error", "code": null } });
                    let _ = tx.send(Ok(Event::default().data(err.to_string()))).await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
            }
            let done = match done {
                Ok(Ok(mut gr)) => {
                    tools::finish_forced_call(&mut gr, internal_stop);
                    Ok(gr)
                }
                Ok(Err(e)) => Err(e),
                Err(_) => Err("generation failed or model swapped".to_string()),
            };
            if let Ok(gr) = done {
                let mut finish_reason = json!(match gr.finish_reason {
                    FinishReason::Length => "length",
                    FinishReason::Stop | FinishReason::Cancelled => "stop",
                });
                if has_tools {
                    let (_, answer) = reasoning::split_reasoning(&format!("{call_prefix}{}", gr.text), started_in_think);
                    let (clean, calls) = tools::parse_tool_calls(&answer, "call_", dialect, &tool_defs);
                    // Text after the first tool call (or of a malformed one) was not streamed.
                    let rest = gate.unstreamed(&clean);
                    if !rest.is_empty() {
                        let c = delta_chunk(&id, created, &model_id, false, rest);
                        let _ = tx.send(Ok(Event::default().data(c))).await;
                    }
                    if !calls.is_empty() {
                        let tc_json: Vec<Value> = calls
                            .iter()
                            .enumerate()
                            .map(|(idx, tc)| {
                                json!({
                                    "index": idx,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": { "name": tc.name, "arguments": tc.arguments.to_string() }
                                })
                            })
                            .collect();
                        let tc_chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{ "index": 0, "delta": { "tool_calls": tc_json }, "finish_reason": null }]
                        });
                        let _ = tx.send(Ok(Event::default().data(tc_chunk.to_string()))).await;
                        finish_reason = json!("tool_calls");
                    }
                }
                // The batcher sends a request's last log-probabilities before it completes it.
                while let Ok(l) = lp_rx.try_recv() {
                    lps.push(l);
                }
                if !lps.is_empty() {
                    let _ = tx
                        .send(Ok(Event::default().data(logprob_chunk(&id, created, &model_id, &lps))))
                        .await;
                }
                trace.finish(std::slice::from_ref(&gr), finish_reason.as_str().unwrap_or("stop"));
                let done_chunk = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                            "created": created,
                    "model": model_id,
                    "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }],
                    "timings": gr.timings
                });
                let _ = tx.send(Ok(Event::default().data(done_chunk.to_string()))).await;
                if include_usage {
                    // stream_options.include_usage: a final chunk with empty choices and usage.
                    let usage_chunk = json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": gr.timings.prompt_n,
                            "completion_tokens": gr.timings.predicted_n,
                            "total_tokens": gr.timings.prompt_n + gr.timings.predicted_n,
                            "prompt_tokens_details": {"dropped_tokens":gr.timings.dropped_tokens,
                                "cached_tokens": gr.timings.cache_n.min(gr.timings.prompt_n)
                            }
                        }
                    });
                    let _ = tx.send(Ok(Event::default().data(usage_chunk.to_string()))).await;
                }
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
            } else {
                let msg = done.err().unwrap_or_default();
                let code = if msg == "request cancelled" {
                    trace.terminate("cancelled");
                    "cancelled"
                } else if msg == "request timed out" {
                    trace.terminate("timeout");
                    "timeout"
                } else {
                    trace.error();
                    "server_error"
                };
                let err_chunk = json!({ "error": { "message": msg, "type": code, "code": code } });
                let _ = tx.send(Ok(Event::default().data(err_chunk.to_string()))).await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
            }
        });
        return Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default()).into_response();
    }

    let _ = multi_slot;
    // n completions run as concurrent requests (batched together on models that support it); each
    // gets its own sampler stream unless the caller pinned a seed, then seed + index.
    let mut receivers = Vec::with_capacity(n_choices);
    for i in 0..n_choices {
        let mut g = greq.clone();
        if i > 0 && g.sampler.seed != 0 {
            g.sampler.seed = g.sampler.seed.wrapping_add(i as u64).max(1);
        }
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        st.batcher.submit_traced(
            Arc::clone(&st),
            batch::BatchJob {
                model_id: model_id.clone(),
                greq: g,
                token_tx: None,
                lp_tx: None,
                done_tx,
            },
            Some(trace.clone()),
        );
        receivers.push(done_rx);
    }
    let mut results = Vec::with_capacity(n_choices);
    for rx in receivers {
        match rx.await {
            Ok(Ok(mut r)) => {
                tools::finish_forced_call(&mut r, internal_stop);
                results.push(r)
            }
            Ok(Err(e)) => {
                let status = if e == "request timed out" {
                    trace.terminate("timeout");
                    StatusCode::REQUEST_TIMEOUT
                } else if e == "request cancelled" {
                    trace.terminate("cancelled");
                    StatusCode::CONFLICT
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                };
                let code = match status {
                    StatusCode::REQUEST_TIMEOUT => "timeout",
                    StatusCode::CONFLICT => "cancelled",
                    _ => "server_error",
                };
                return generation_error(status, &e, code);
            }
            Err(e) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        }
    }
    let build_choice = |index: usize, gr: &raptor_engine::GenResult| -> Value {
        let (reasoning_opt, answer_text) = reasoning::split_reasoning(&format!("{call_prefix}{}", gr.text), started_in_think);
        let (mut msg_obj, finish_reason) = if has_tools {
            let (clean, calls) = tools::parse_tool_calls(&answer_text, "call_", dialect, &tool_defs);
            if !calls.is_empty() {
                let tc_json: Vec<Value> = calls
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.id,
                            "type": "function",
                            "function": { "name": tc.name, "arguments": tc.arguments.to_string() }
                        })
                    })
                    .collect();
                let content_val = if clean.is_empty() { Value::Null } else { json!(clean) };
                (
                    json!({ "role": "assistant", "content": content_val, "tool_calls": tc_json }),
                    json!("tool_calls"),
                )
            } else {
                (
                    json!({ "role": "assistant", "content": answer_text }),
                    json!(match gr.finish_reason {
                        FinishReason::Length => "length",
                        FinishReason::Stop | FinishReason::Cancelled => "stop",
                    }),
                )
            }
        } else {
            (
                json!({ "role": "assistant", "content": answer_text }),
                json!(match gr.finish_reason {
                    FinishReason::Length => "length",
                    FinishReason::Stop | FinishReason::Cancelled => "stop",
                }),
            )
        };
        if let Some(r_txt) = reasoning_opt {
            if let Some(obj) = msg_obj.as_object_mut() {
                obj.insert("reasoning_content".into(), json!(r_txt));
            }
        }
        let mut choice = json!({ "index": index, "message": msg_obj, "finish_reason": finish_reason });
        if req.logprobs {
            let content = logprob_entries(&gr.logprobs);
            choice["logprobs"] = json!({ "content": content });
        }
        choice
    };
    let choices: Vec<Value> = results.iter().enumerate().map(|(i, gr)| build_choice(i, gr)).collect();
    trace.finish(&results, choices[0]["finish_reason"].as_str().unwrap_or("stop"));
    let gr = &results[0];
    let (prompt_n, completion_n) = (gr.timings.prompt_n, results.iter().map(|r| r.timings.predicted_n).sum::<usize>());
    Json(json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model_id,
        "choices": choices,
        "usage": {
            "prompt_tokens": prompt_n,
            "completion_tokens": completion_n,
            "total_tokens": prompt_n + completion_n,
            "prompt_tokens_details": {"dropped_tokens":gr.timings.dropped_tokens,
                "cached_tokens": gr.timings.cache_n.min(prompt_n)
            }
        },
        "timings": gr.timings
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
pub(crate) struct CompReq {
    #[serde(default)]
    pub(crate) protect_context: bool,
    pub(crate) model: String,
    /// A string, or a list whose first string is used (n > 1 prompts are not batched).
    pub(crate) prompt: Value,
    #[serde(default = "def_max_tok")]
    pub(crate) max_tokens: usize,
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) top_k: Option<usize>,
    #[serde(default, deserialize_with = "de_stop")]
    pub(crate) stop: Vec<String>,
    #[serde(default)]
    pub(crate) stream: bool,
    pub(crate) seed: Option<i64>,
    pub(crate) timeout_ms: Option<u64>,
}

pub(crate) async fn completions(
    State(st): State<Arc<AppState>>,
    axum::Extension(trace): axum::Extension<crate::telemetry::Trace>,
    Json(req): Json<CompReq>,
) -> Response {
    let deadline = match request_deadline(req.timeout_ms) {
        Ok(deadline) => deadline,
        Err(e) => return oai_error(StatusCode::BAD_REQUEST, e),
    };
    let control = raptor_engine::RequestControl::new(deadline);
    let guard = CancelOnDrop(control.clone());
    trace.request(&req.model, req.stream, req.temperature, req.seed);
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let Some(entry) = st.find_model(&req.model) else {
        return oai_error(StatusCode::NOT_FOUND, "model not found");
    };
    trace.model(&entry);
    let prompt = match &req.prompt {
        Value::String(s) => s.clone(),
        Value::Array(a) => match a.first() {
            Some(Value::String(s)) => s.clone(),
            None => String::new(),
            _ => return oai_error(StatusCode::BAD_REQUEST, "prompt must be a string or a list of strings"),
        },
        _ => return oai_error(StatusCode::BAD_REQUEST, "prompt must be a string or a list of strings"),
    };
    if st.engine_kind(&entry) != "native-vulkan" {
        return oai_error(
            StatusCode::NOT_IMPLEMENTED,
            "this endpoint needs the native engine; the model is served by a llama-server bridge",
        );
    }
    if let Err(e) = st.ensure_native(&entry).await {
        return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    trace.ready(st.active_profile(|p| p.load_id));
    let max_tokens = if req.protect_context {
        let Some(n) = st.input_count(&entry, prompt.clone(), false).await else {
            return oai_error(StatusCode::BAD_REQUEST, "Cannot count the complete input");
        };
        match protected_limit(st.max_ctx_of(&entry.id), n, req.max_tokens) {
            Ok(n) => n,
            Err(e) => return oai_error(StatusCode::BAD_REQUEST, e),
        }
    } else {
        req.max_tokens
    };
    let greq = GenRequest {
        control,
        prompt: prompt.into(),
        parse_special: false,
        max_tokens,
        // Plain completions keep their historical greedy default when no temperature is given.
        sampler: SamplerParams {
            seed: sampler_seed(req.seed),
            ..preset_sampler(&st, &entry.id, Some(req.temperature.unwrap_or(0.0)), req.top_p, req.top_k)
        },
        stop: req.stop,
        json_mode: false,
        json_schema: None,
        logprobs: None,
        thinking: None,
        images: Vec::new(),
        numbered_lookup_sources: Vec::new(),
    };
    trace.params(&greq, st.max_ctx_of(&entry.id));
    let id = format!("cmpl-{}", Uuid::new_v4());
    let created = unix_now();
    let model_id = entry.id.clone();
    let finish = |f: FinishReason| match f {
        FinishReason::Length => "length",
        FinishReason::Stop | FinishReason::Cancelled => "stop",
    };
    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    if req.stream {
        let (tok_tx, mut tok_rx) = mpsc::channel::<String>(batch::TOKEN_CHANNEL_CAP);
        st.batcher.submit_traced(
            Arc::clone(&st),
            batch::BatchJob {
                model_id: model_id.clone(),
                greq,
                token_tx: Some(tok_tx),
                lp_tx: None,
                done_tx,
            },
            Some(trace.clone()),
        );
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(1024);
        tokio::spawn(async move {
            let _guard = guard;
            let chunk = |text: &str, fr: Option<&str>| {
                json!({ "id": id, "object": "text_completion", "created": created, "model": model_id,
                        "choices": [{ "index": 0, "text": text, "logprobs": null, "finish_reason": fr }] })
                .to_string()
            };
            loop {
                // Watch the client too: returning drops the receivers, which cancels the job.
                let piece = tokio::select! {
                    p = tok_rx.recv() => match p { Some(p) => p, None => break },
                    _ = tx.closed() => { trace.terminate("cancelled"); return; },
                };
                if piece.is_empty() {
                    continue;
                }
                if tx.send(Ok(Event::default().data(chunk(&piece, None)))).await.is_err() {
                    return;
                }
            }
            let done = tokio::select! {
                d = done_rx => d,
                _ = tx.closed() => { trace.terminate("cancelled"); return; },
            };
            match done {
                Ok(Ok(gr)) if gr.finish_reason != FinishReason::Cancelled => {
                    trace.finish(std::slice::from_ref(&gr), finish(gr.finish_reason));
                    let final_chunk = json!({"id":id,"object":"text_completion","created":created,"model":model_id,
                        "choices":[{"index":0,"text":"","logprobs":null,"finish_reason":finish(gr.finish_reason)}],
                        "timings":gr.timings});
                    let _ = tx.send(Ok(Event::default().data(final_chunk.to_string()))).await;
                }
                other => {
                    if let Ok(Ok(gr)) = &other {
                        trace.finish(std::slice::from_ref(gr), "cancelled");
                    }
                    let msg = match other {
                        Ok(Err(e)) => e,
                        Ok(Ok(_)) => "generation was cancelled before it finished".to_string(),
                        Err(_) => "generation failed or model swapped".to_string(),
                    };
                    let code = if msg == "request cancelled" {
                        trace.terminate("cancelled");
                        "cancelled"
                    } else if msg == "request timed out" {
                        trace.terminate("timeout");
                        "timeout"
                    } else {
                        trace.error();
                        "server_error"
                    };
                    let err = json!({ "error": { "message": msg, "type": code, "code": code } });
                    let _ = tx.send(Ok(Event::default().data(err.to_string()))).await;
                }
            }
            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
        });
        return Sse::new(ReceiverStream::new(rx)).keep_alive(KeepAlive::default()).into_response();
    }
    st.batcher.submit_traced(
        Arc::clone(&st),
        batch::BatchJob {
            model_id: model_id.clone(),
            greq,
            token_tx: None,
            lp_tx: None,
            done_tx,
        },
        Some(trace.clone()),
    );
    match done_rx.await {
        Ok(Ok(gr)) => {
            trace.finish(std::slice::from_ref(&gr), finish(gr.finish_reason));
            Json(json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{ "index": 0, "text": gr.text, "logprobs": null, "finish_reason": finish(gr.finish_reason) }],
                "usage": {
                    "prompt_tokens": gr.timings.prompt_n,
                    "completion_tokens": gr.timings.predicted_n,
                    "total_tokens": gr.timings.prompt_n + gr.timings.predicted_n,
                    "prompt_tokens_details": {"dropped_tokens":gr.timings.dropped_tokens,
                        "cached_tokens": gr.timings.cache_n.min(gr.timings.prompt_n)
                    }
                },
                "timings": gr.timings
            }))
            .into_response()
        }
        Ok(Err(e)) => {
            let status = if e == "request timed out" {
                trace.terminate("timeout");
                StatusCode::REQUEST_TIMEOUT
            } else if e == "request cancelled" {
                trace.terminate("cancelled");
                StatusCode::CONFLICT
            } else {
                trace.error();
                StatusCode::INTERNAL_SERVER_ERROR
            };
            let code = match status {
                StatusCode::REQUEST_TIMEOUT => "timeout",
                StatusCode::CONFLICT => "cancelled",
                _ => "server_error",
            };
            generation_error(status, &e, code)
        }
        Err(e) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct EmbReq {
    pub(crate) model: String,
    pub(crate) input: Value,
}

pub(crate) async fn embeddings(
    State(st): State<Arc<AppState>>,
    axum::Extension(trace): axum::Extension<crate::telemetry::Trace>,
    Json(req): Json<EmbReq>,
) -> Response {
    trace.request(&req.model, false, None, None);
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let Some(entry) = st.find_model(&req.model) else {
        return oai_error(StatusCode::NOT_FOUND, "model not found");
    };
    trace.model(&entry);
    if st.engine_kind(&entry) != "native-vulkan" {
        return oai_error(
            StatusCode::NOT_IMPLEMENTED,
            "this endpoint needs the native engine; the model is served by a llama-server bridge",
        );
    }
    if let Err(e) = st.ensure_native(&entry).await {
        return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let inputs: Vec<String> = match req.input {
        Value::String(s) => vec![s],
        Value::Array(a) => a.into_iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect(),
        _ => Vec::new(),
    };
    const MAX_EMBED_INPUTS: usize = 256;
    if inputs.len() > MAX_EMBED_INPUTS {
        return oai_error(
            StatusCode::BAD_REQUEST,
            format!("at most {MAX_EMBED_INPUTS} inputs per embeddings request"),
        );
    }
    let st_c = Arc::clone(&st);
    let model_id = entry.id.clone();
    let res = tokio::task::spawn_blocking(move || {
        let mut guard = st_c.native.blocking_lock();
        let Some(active) = guard.as_mut() else {
            return Err("native engine unloaded before request ran".to_string());
        };
        if active.id != model_id {
            return Err(format!("model mismatch: requested '{model_id}' but '{}' is loaded", active.id));
        }
        let mut data = Vec::with_capacity(inputs.len());
        let mut n_tokens = 0usize;
        for (idx, txt) in inputs.iter().enumerate() {
            let (vec, n) = match active.engine.embed_text(txt) {
                Ok(v) => v,
                Err(e) => {
                    let msg = e.to_string();
                    if e.is_device_lost() {
                        st_c.forget_native_after_device_loss(&mut guard, &model_id);
                    }
                    return Err(msg);
                }
            };
            n_tokens += n;
            data.push(json!({ "object": "embedding", "index": idx, "embedding": vec }));
        }
        st_c.governor.blocking_lock().touch(&model_id, Instant::now());
        Ok((data, n_tokens))
    })
    .await;
    match res {
        Ok(Ok((data, n_tokens))) => {
            trace.input(n_tokens);
            Json(json!({
                "object": "list",
                "model": entry.id,
                "data": data,
                "usage": { "prompt_tokens": n_tokens, "total_tokens": n_tokens }
            }))
            .into_response()
        }
        Ok(Err(e)) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// OpenAI `logprobs.content` entries for a run of generated tokens.
fn logprob_entries(lps: &[raptor_engine::TokenLogprob]) -> Vec<Value> {
    let tok = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    lps.iter()
        .map(|t| {
            json!({
                "token": tok(&t.bytes),
                "logprob": t.logprob,
                "bytes": t.bytes,
                "top_logprobs": t.top.iter().map(|(_, b, lp)| json!({ "token": tok(b), "logprob": lp, "bytes": b })).collect::<Vec<_>>()
            })
        })
        .collect()
}

/// A stream chunk with an empty delta that carries only log-probabilities.
fn logprob_chunk(id: &str, created: u64, model: &str, lps: &[raptor_engine::TokenLogprob]) -> String {
    json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{ "index": 0, "delta": {}, "logprobs": { "content": logprob_entries(lps) }, "finish_reason": null }]
    })
    .to_string()
}

// Per-token stream chunks are serialized from typed structs instead of `json!` Value trees.
#[derive(serde::Serialize)]
struct StreamChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [ChunkChoice<'a>; 1],
}

#[derive(serde::Serialize)]
struct ChunkChoice<'a> {
    index: u32,
    delta: ChunkDelta<'a>,
    finish_reason: Option<&'static str>,
}

#[derive(serde::Serialize)]
struct ChunkDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
}

/// One `chat.completion.chunk` carrying a reasoning or content delta.
fn delta_chunk(id: &str, created: u64, model: &str, reasoning: bool, s: &str) -> String {
    let delta = if reasoning {
        ChunkDelta {
            reasoning_content: Some(s),
            content: None,
        }
    } else {
        ChunkDelta {
            reasoning_content: None,
            content: Some(s),
        }
    };
    let c = StreamChunk {
        id,
        object: "chat.completion.chunk",
        created,
        model,
        choices: [ChunkChoice {
            index: 0,
            delta,
            finish_reason: None,
        }],
    };
    serde_json::to_string(&c).unwrap_or_default()
}

#[test]
fn strict_context_preserves_prompt_and_limits_generation() {
    assert_eq!(protected_limit(4096, 3900, 1024), Ok(196));
    assert_eq!(protected_limit(4096, 200, 256), Ok(256));
    assert!(protected_limit(4096, 4096, usize::MAX).is_err());
    assert!(protected_limit(4096, usize::MAX, 100).is_err());
}

#[test]
fn dropping_a_request_guard_only_cancels_its_request() {
    let control = raptor_engine::RequestControl::default();
    let other = raptor_engine::RequestControl::default();
    {
        let _guard = CancelOnDrop(control.clone());
        assert!(control.check().is_ok());
    }
    assert!(matches!(control.check(), Err(raptor_engine::EngineError::Cancelled)));
    assert!(other.check().is_ok());
}

#[test]
fn request_deadline_is_optional_and_zero_expires_immediately() {
    assert!(request_deadline(None).unwrap().is_none());
    let deadline = request_deadline(Some(0)).unwrap();
    let control = raptor_engine::RequestControl::new(deadline);
    assert!(matches!(control.check(), Err(raptor_engine::EngineError::Timeout)));
    let chat: ChatReq = serde_json::from_value(json!({"model":"a","messages":[],"timeout_ms":10})).unwrap();
    let completion: CompReq = serde_json::from_value(json!({"model":"a","prompt":"x","timeout_ms":10})).unwrap();
    assert_eq!(chat.timeout_ms, Some(10));
    assert_eq!(completion.timeout_ms, Some(10));
}

#[tokio::test]
async fn deadline_error_has_typed_openai_response() {
    let response = generation_error(StatusCode::REQUEST_TIMEOUT, "request timed out", "timeout");
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    let body = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["error"]["type"], "timeout");
    assert_eq!(body["error"]["code"], "timeout");
}

#[tokio::test]
async fn cancelling_forwarding_drops_a_silent_upstream_future() {
    struct DropSignal(Option<tokio::sync::oneshot::Sender<()>>);
    impl Drop for DropSignal {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }
    let control = raptor_engine::RequestControl::default();
    let worker_control = control.clone();
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
    let (dropped_tx, dropped_rx) = tokio::sync::oneshot::channel();
    let worker = tokio::spawn(async move {
        controlled(&worker_control, async move {
            let _signal = DropSignal(Some(dropped_tx));
            let _ = entered_tx.send(());
            std::future::pending::<()>().await
        })
        .await
    });
    entered_rx.await.unwrap();
    control.cancel();
    assert!(matches!(worker.await.unwrap(), Err(raptor_engine::EngineError::Cancelled)));
    assert!(dropped_rx.await.is_ok());
}

#[test]
fn reasoning_controls_are_forwarded_and_off_wins() {
    let req: ChatReq = serde_json::from_value(json!({"model":"a","messages":[],"reasoning_effort":"none",
        "reasoning_max_tokens":125,"chat_template_kwargs":{"enable_thinking":true}}))
    .unwrap();
    assert_eq!(thinking_settings(&req, true), (Some("off".to_owned()), false));
    assert_eq!(upstream_chat_body(&req, "a")["reasoning_max_tokens"], 125);
}
