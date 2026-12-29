//! A separate, opt-in inference listener. Only the local admin router can change it.
use crate::{authorized, inference_routes, oai_error, AppState, MAX_BODY_BYTES};
use axum::{
    extract::{DefaultBodyLimit, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{net::Ipv4Addr, sync::Arc};
use tokio::{net::TcpListener, task::JoinHandle};
use tower_http::limit::RequestBodyLimitLayer;
use uuid::Uuid;

#[derive(Serialize)]
struct Key {
    id: Uuid,
    label: String,
    #[serde(skip)]
    secret: String,
}

pub(crate) struct Session {
    id: Uuid,
    port: u16,
    lan: bool,
    keys: Vec<Key>,
    server: JoinHandle<()>,
}

#[derive(Deserialize)]
pub(crate) struct NewKey {
    label: String,
    secret: String,
}

fn add_key(keys: &mut Vec<Key>, input: NewKey) -> Result<(), String> {
    let label = input.label.trim();
    if label.is_empty() || label.len() > 100 || keys.iter().any(|k| k.label == label) {
        return Err("Give each key a different name (1–100 bytes).".into());
    }
    if input.secret.is_empty() || input.secret.len() > 512 || !input.secret.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("Use 1–512 printable ASCII characters without spaces for each API key.".into());
    }
    if keys.iter().any(|k| k.secret == input.secret) {
        return Err("This API key is already in use.".into());
    }
    keys.push(Key {
        id: Uuid::new_v4(),
        label: label.into(),
        secret: input.secret,
    });
    Ok(())
}

#[derive(Clone)]
enum Access {
    Server(Arc<AppState>, Uuid),
    Desktop(tokio::sync::watch::Receiver<Vec<String>>, bool),
}

async fn guest_auth(State(access): State<Access>, req: Request, next: Next) -> Response {
    if let Some(origin) = req.headers().get("origin") {
        let authority = origin
            .to_str()
            .ok()
            .and_then(|s| s.strip_prefix("https://").or_else(|| s.strip_prefix("http://")));
        let host = req.headers().get("host").and_then(|s| s.to_str().ok());
        if !matches!((authority, host), (Some(a), Some(h)) if a.eq_ignore_ascii_case(h)) {
            return oai_error(StatusCode::FORBIDDEN, "cross-origin request blocked");
        }
    }
    let allowed = match access {
        // An accepted keep-alive connection can outlive its listener. Never let
        // an old session inherit a later session's keys or open access.
        Access::Server(st, id) => {
            let guard = st.sharing.lock().await;
            let Some(session) = guard.as_ref().filter(|s| s.id == id) else {
                return oai_error(StatusCode::FORBIDDEN, "sharing stopped");
            };
            authorized(&req, session.keys.iter().map(|k| k.secret.as_str()))
        }
        Access::Desktop(keys, tunnel) => {
            if tunnel && req.headers().get("x-forwarded-proto").is_none_or(|p| p != "https") {
                return oai_error(StatusCode::FORBIDDEN, "Use the HTTPS tunnel URL.");
            }
            if keys.has_changed().is_err() {
                return oai_error(StatusCode::FORBIDDEN, "sharing stopped");
            }
            let current = keys.borrow();
            !current.is_empty() && current.iter().all(|k| !k.is_empty()) && authorized(&req, current.iter().map(String::as_str))
        }
    };
    if !allowed {
        return oai_error(StatusCode::UNAUTHORIZED, "invalid or missing API key");
    }
    let mut response = next.run(req).await;
    if response.status().is_server_error() {
        // Backend failures can include local paths and bridge details.
        return oai_error(response.status(), "Inference failed. Contact the server owner.");
    }
    response.headers_mut().insert("cache-control", "no-store".parse().unwrap());
    response
}

impl AppState {
    /// Dropping the sender invalidates all connections for this desktop session.
    pub fn desktop_guest_router(
        self: &Arc<Self>,
        keys: tokio::sync::watch::Receiver<Vec<String>>,
        tunnel: bool,
    ) -> Result<axum::Router, String> {
        if self.cfg.allow_remote_host {
            return Err("Sharing requires local-only administration.".into());
        }
        Ok(self.guest_router(Access::Desktop(keys, tunnel)))
    }

    fn guest_router(self: &Arc<Self>, access: Access) -> axum::Router {
        inference_routes(self)
            .layer(middleware::from_fn_with_state(access, guest_auth))
            .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
            .layer(RequestBodyLimitLayer::new(MAX_BODY_BYTES))
            .with_state(self.clone())
    }

    /// Start a guest server from the CLI. Keys are independent of administrative credentials.
    pub async fn start_sharing(self: &Arc<Self>, port: u16, lan: bool, secrets: Vec<String>) -> Result<(), String> {
        let keys = secrets
            .into_iter()
            .enumerate()
            .map(|(i, secret)| NewKey {
                label: format!("CLI key {}", i + 1),
                secret,
            })
            .collect();
        self.start_guest(port, lan, keys).await
    }

    async fn start_guest(self: &Arc<Self>, port: u16, lan: bool, inputs: Vec<NewKey>) -> Result<(), String> {
        if self.cfg.allow_remote_host {
            return Err("Start RaptorLLM with local-only administration to enable sharing.".into());
        }
        let mut guard = self.sharing.lock().await;
        if guard.is_some() {
            return Err("Sharing is already running.".into());
        }
        let mut keys = Vec::new();
        for key in inputs {
            add_key(&mut keys, key)?;
        }
        let ip = if lan { Ipv4Addr::UNSPECIFIED } else { Ipv4Addr::LOCALHOST };
        let listener = TcpListener::bind((ip, port))
            .await
            .map_err(|e| format!("Cannot open sharing port {port}. {e}"))?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        let id = Uuid::new_v4();
        let router = self.guest_router(Access::Server(self.clone(), id));
        if keys.is_empty() {
            tracing::warn!(
                "Anyone who can reach the sharing port can use your models. We strongly recommend an API key when sharing online."
            );
        }
        tracing::info!(%addr, key_count = keys.len(), "RaptorLLM guest API listening");
        let server = tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, router).await {
                tracing::error!(%e, "Guest listener failed");
            }
        });
        *guard = Some(Session {
            id,
            port: addr.port(),
            lan,
            keys,
            server,
        });
        Ok(())
    }

    pub(crate) async fn stop_sharing(&self) {
        let mut guard = self.sharing.lock().await;
        if let Some(session) = guard.take() {
            session.server.abort();
            let _ = session.server.await;
            tracing::info!("RaptorLLM sharing stopped");
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Action {
    Start {
        port: u16,
        lan: bool,
        open: bool,
        keys: Vec<NewKey>,
    },
    Stop,
    Add {
        key: NewKey,
    },
    Revoke {
        id: Uuid,
    },
}

pub(crate) async fn status(State(st): State<Arc<AppState>>) -> Response {
    if st.cfg.allow_remote_host {
        return Json(json!({"available": false})).into_response();
    }
    let guard = st.sharing.lock().await;
    let info = match guard.as_ref() {
        None => json!({"available": true, "running": false}),
        Some(s) => json!({"available":true, "running":true, "port":s.port, "lan":s.lan, "keys":s.keys}),
    };
    Json(info).into_response()
}

pub(crate) async fn update(State(st): State<Arc<AppState>>, Json(action): Json<Action>) -> Response {
    if st.cfg.allow_remote_host {
        return oai_error(StatusCode::FORBIDDEN, "Sharing controls require a local-only server.");
    }
    let result = match action {
        Action::Start { port, lan, keys, open } => {
            if open != keys.is_empty() {
                return oai_error(StatusCode::BAD_REQUEST, "Supply API keys or explicitly choose open access.");
            }
            st.start_guest(port, lan, keys).await
        }
        Action::Stop => {
            st.stop_sharing().await;
            Ok(())
        }
        action => {
            let mut guard = st.sharing.lock().await;
            let Some(session) = guard.as_mut() else {
                return oai_error(StatusCode::CONFLICT, "Sharing is off.");
            };
            match action {
                Action::Add { key } => add_key(&mut session.keys, key),
                Action::Revoke { id } => {
                    if session.keys.len() <= 1 {
                        return oai_error(
                            StatusCode::CONFLICT,
                            "Add a replacement key or stop sharing before removing the last key.",
                        );
                    }
                    session.keys.retain(|k| k.id != id);
                    Ok(())
                }
                _ => unreachable!(),
            }
        }
    };
    match result {
        Ok(()) => status(State(st)).await,
        Err(e) => oai_error(StatusCode::BAD_REQUEST, e),
    }
}
