mod keys;
mod tunnel;

use super::{egui, AppState, Color32, Ui, MINT};
use anyhow::{Context, Result};
use keys::{Change, Keys};
use std::{
    net::{IpAddr, Ipv4Addr},
    sync::Arc,
    time::Duration,
};
use tokio::{
    net::TcpListener,
    sync::{oneshot, watch},
    task::JoinHandle,
};

#[derive(Clone, Copy, PartialEq, Default)]
enum Mode {
    #[default]
    Local,
    Lan,
    Public,
}

struct Session {
    credentials: watch::Sender<Vec<String>>,
    urls: watch::Receiver<Vec<String>>,
    failure: oneshot::Receiver<String>,
    task: JoinHandle<()>,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Session {
    fn start(state: &Arc<AppState>, keys: &Keys, mode: Mode, port: u16) -> Result<Self> {
        let (credentials, rx) = watch::channel(keys.secrets());
        let router = state.desktop_guest_router(rx, mode == Mode::Public).map_err(anyhow::Error::msg)?;
        let directory = keys.directory.clone();
        let (tx, urls) = watch::channel(Vec::new());
        let (error, failure) = oneshot::channel();
        let task = tokio::spawn(async move {
            let result = if mode == Mode::Public {
                tunnel::run(tunnel::PROVIDER, directory, router, tx).await
            } else {
                listen(mode == Mode::Lan, port, router, tx).await
            };
            let message = result.err().map(|e| format!("{e:#}")).unwrap_or_default();
            let _ = error.send(message);
        });
        Ok(Self {
            credentials,
            urls,
            failure,
            task,
        })
    }
}

async fn listen(lan: bool, port: u16, router: axum::Router, urls: watch::Sender<Vec<String>>) -> Result<()> {
    let bind = if lan { Ipv4Addr::UNSPECIFIED } else { Ipv4Addr::LOCALHOST };
    let listener = TcpListener::bind((bind, port))
        .await
        .with_context(|| format!("Cannot open port {port}"))?;
    let port = listener.local_addr()?.port();
    let mut addresses = Vec::new();
    if lan {
        for interface in if_addrs::get_if_addrs().unwrap_or_default() {
            if let IpAddr::V4(ip) = interface.ip() {
                if !ip.is_loopback() && !ip.is_unspecified() && !ip.is_link_local() {
                    addresses.push(format!("http://{ip}:{port}/v1"));
                }
            }
        }
        addresses.sort();
        addresses.dedup();
    }
    addresses.push(format!("http://127.0.0.1:{port}/v1"));
    urls.send_replace(addresses);
    axum::serve(listener, router).await?;
    Ok(())
}

#[derive(Default)]
pub(super) struct Sharing {
    store: Option<Result<Keys>>,
    session: Option<Session>,
    mode: Mode,
    port: Option<u16>,
    name: String,
    custom: String,
    confirm: Option<Change>,
    message: String,
    error: String,
}

impl Sharing {
    pub fn show(&mut self, ui: &mut Ui, state: &Arc<AppState>) {
        ui.heading("Inference API");
        let store = self.store.get_or_insert_with(|| {
            raptor_server::history_directory()
                .context("No private state directory available.")
                .and_then(Keys::open)
        });
        let keys = match store {
            Ok(keys) => keys,
            Err(e) => {
                ui.colored_label(Color32::LIGHT_RED, format!("{e:#}"));
                if ui.button("Retry").clicked() {
                    self.store = None;
                }
                return;
            }
        };
        if let Some(session) = &mut self.session {
            ui.ctx().request_repaint_after(Duration::from_millis(500));
            match session.failure.try_recv() {
                Ok(message) => {
                    self.error = message;
                    self.session = None;
                }
                Err(oneshot::error::TryRecvError::Closed) => {
                    self.error = "API stopped unexpectedly.".into();
                    self.session = None;
                }
                Err(oneshot::error::TryRecvError::Empty) => {}
            }
        }
        ui.horizontal_wrapped(|ui| {
            ui.add_enabled_ui(self.session.is_none(), |ui| {
                for (mode, title) in [
                    (Mode::Local, "This PC"),
                    (Mode::Lan, "Local network"),
                    (Mode::Public, "Public HTTPS"),
                ] {
                    if ui.selectable_value(&mut self.mode, mode, title).changed() {
                        self.error.clear();
                        self.message.clear();
                    }
                }
                if self.mode != Mode::Public {
                    ui.label("Port");
                    ui.add(egui::DragValue::new(self.port.get_or_insert(8091)).range(1..=65535));
                }
            });
        });
        match self.mode {
            Mode::Local => ui.weak("Only apps on this computer can connect. Use the base URL and an API key."),
            Mode::Lan => ui.colored_label(Color32::YELLOW, "All IPv4 interfaces · Plain HTTP exposes keys and prompts. Use a trusted network only."),
            Mode::Public => ui.colored_label(Color32::YELLOW, "Free temporary URL · localhost.run handles HTTPS and can read prompts, replies and API keys. Use a dedicated key and revoke it after sharing."),
        };
        if let Some(session) = &self.session {
            let urls = session.urls.borrow().clone();
            let connecting = urls.is_empty();
            if self.mode == Mode::Lan && urls.len() == 1 {
                ui.weak("No LAN address detected. Check your network adapter.");
            }
            for url in urls {
                ui.horizontal_wrapped(|ui| {
                    ui.monospace(&url);
                    if ui.button("Copy URL").clicked() {
                        ui.ctx().copy_text(url);
                        self.message = "Base URL copied.".into();
                    }
                });
            }
            ui.horizontal(|ui| {
                ui.colored_label(MINT, if connecting { "Connecting…" } else { "Sharing inference only" });
                if ui.button(if connecting { "Cancel" } else { "Stop sharing" }).clicked() {
                    self.session = None;
                    self.message = "Sharing stopped.".into();
                }
            });
        } else if ui
            .button(if self.mode == Mode::Public {
                "Start public tunnel"
            } else {
                "Start API"
            })
            .clicked()
        {
            self.message.clear();
            self.error.clear();
            match Session::start(state, keys, self.mode, self.port.unwrap_or(8091)) {
                Ok(session) => self.session = Some(session),
                Err(e) => self.error = e.to_string(),
            }
            ui.ctx().request_repaint();
        }
        ui.separator();
        ui.strong("API keys");
        ui.weak("Saved on this device. Create one key per user. All keys grant the same inference access.");
        for (index, key) in keys.entries.iter().enumerate() {
            ui.horizontal_wrapped(|ui| {
                ui.label(&key.label);
                if ui.button("Copy key").clicked() {
                    ui.ctx().copy_text(key.secret.clone());
                    self.message = format!("Copied the key for {}.", key.label);
                }
                if ui.button("Rotate").clicked() {
                    self.confirm = Some(Change::Rotate(index));
                }
                if index > 0 && ui.button("Revoke").clicked() {
                    self.confirm = Some(Change::Revoke(index));
                }
            });
        }
        let mut change = None;
        if let Some(Change::Rotate(i) | Change::Revoke(i)) = &self.confirm {
            let action = if matches!(self.confirm, Some(Change::Rotate(_))) {
                "Rotate"
            } else {
                "Revoke"
            };
            let label = &keys.entries[*i].label;
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(Color32::YELLOW, format!("{action} {label}? The old key will stop working."));
                if ui.button("Confirm").clicked() {
                    change = self.confirm.take();
                }
                if ui.button("Cancel").clicked() {
                    self.confirm = None;
                }
            });
        } else {
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.name)
                        .desired_width(140.)
                        .hint_text("User name"),
                );
                ui.add(
                    egui::TextEdit::singleline(&mut self.custom)
                        .desired_width(210.)
                        .password(true)
                        .hint_text("Custom key (optional)"),
                );
                if ui
                    .add_enabled(!self.name.trim().is_empty(), egui::Button::new("Create key"))
                    .clicked()
                {
                    change = Some(Change::Add(self.name.clone(), self.custom.clone()));
                }
            });
        }
        if let Some(change) = change {
            self.message.clear();
            self.error.clear();
            let adding = matches!(change, Change::Add(..));
            match keys.change(change) {
                Ok(()) => {
                    if adding {
                        self.name.clear();
                        self.custom.clear();
                    }
                    if let Some(session) = &self.session {
                        session.credentials.send_replace(keys.secrets());
                    }
                    self.message = "API keys updated.".into();
                }
                Err(e) => self.error = e.to_string(),
            }
        }
        if !self.error.is_empty() {
            ui.colored_label(Color32::LIGHT_RED, &self.error);
        } else if !self.message.is_empty() {
            ui.colored_label(MINT, &self.message);
        }
    }
}
