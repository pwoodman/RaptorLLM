use anyhow::{bail, ensure, Context, Result};
use axum::Router;
use hyper_util::{rt::TokioIo, service::TowerToHyperService};
use russh::{
    client::{self, Msg},
    keys::{PublicKeyBase64, PublicKeyOrCertificate},
    Channel, ChannelMsg,
};
use std::{fs, io::Write, path::PathBuf, time::Duration};
use tokio::{
    sync::{mpsc, watch},
    task::JoinSet,
};

pub(super) const PROVIDER: (&str, u16) = ("localhost.run", 22);

struct Proxy {
    pin: PathBuf,
    incoming: mpsc::Sender<Channel<Msg>>,
}

impl client::Handler for Proxy {
    type Error = anyhow::Error;

    async fn check_server_key(&mut self, presented: &PublicKeyOrCertificate) -> Result<bool> {
        let PublicKeyOrCertificate::PublicKey { key, .. } = presented else {
            return Ok(false);
        };
        let identity = key.public_key_base64();
        ensure!(!identity.is_empty(), "Invalid tunnel host key.");
        match fs::read_to_string(&self.pin) {
            Ok(saved) => ensure!(
                saved == identity,
                "Tunnel host key changed. Verify localhost.run before replacing the saved host key."
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                // Trust on first use, separate from the user's SSH configuration.
                let mut file = tempfile::NamedTempFile::new_in(self.pin.parent().context("No tunnel state folder.")?)?;
                file.write_all(identity.as_bytes())?;
                file.persist_noclobber(&self.pin)?;
            }
            Err(e) => return Err(e.into()),
        }
        Ok(true)
    }

    async fn server_channel_open_forwarded_tcpip(
        &mut self,
        channel: Channel<Msg>,
        _: &str,
        port: u32,
        _: &str,
        _: u32,
        reply: client::ChannelOpenHandle,
        _: &mut client::Session,
    ) -> Result<()> {
        if port == 80 {
            if let Ok(slot) = self.incoming.try_reserve() {
                reply.accept().await;
                slot.send(channel);
            }
        }
        Ok(())
    }
}

fn endpoint(line: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(line);
    text.split("https://").skip(1).find_map(|tail| {
        let host = tail.split([' ', '\r', '\n', '\t', '\x1b', '/']).next()?;
        let name = host
            .strip_suffix(".app.lhr.life")
            .or_else(|| host.strip_suffix(".lhr.life"))
            .or_else(|| host.strip_suffix(".localhost.run"))?;
        (!name.is_empty()
            && name.len() <= 63
            && name != "admin"
            && name != "www"
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
        .then(|| format!("https://{host}/v1"))
    })
}

pub(super) async fn run(address: (&str, u16), directory: PathBuf, router: Router, urls: watch::Sender<Vec<String>>) -> Result<()> {
    let (incoming, mut connections) = mpsc::channel(16);
    let handler = Proxy {
        pin: directory.join("localhost.run.hostkey"),
        incoming,
    };
    let mut config = client::Config::default();
    config.keepalive_interval = Some(Duration::from_secs(30));
    config.keepalive_max = 3;
    let deadline = tokio::time::sleep(Duration::from_secs(30));
    tokio::pin!(deadline);
    let connect = async {
        let mut ssh = client::connect(config.into(), address, handler).await?;
        ensure!(ssh.authenticate_none("nokey").await?.success(), "Free tunnel login refused.");
        ssh.tcpip_forward("localhost", 80).await?;
        let shell = ssh.channel_open_session().await?;
        // Free endpoints can omit the scheme unless proxy headers are explicitly requested.
        shell.exec(true, "--inject-http-proxy-headers").await?;
        Ok::<_, anyhow::Error>((ssh, shell))
    };
    let timeout = "Tunnel timed out. Check internet access and outbound SSH on port 22.";
    let (_ssh, mut shell) = tokio::select! {
        result = connect => result?,
        _ = &mut deadline => bail!(timeout),
    };
    let mut pending = Vec::new();
    let mut serving = JoinSet::new();
    let mut ready = false;
    loop {
        tokio::select! {
            _ = &mut deadline, if !ready => bail!(timeout),
            message = shell.wait() => match message {
                Some(ChannelMsg::Data { data } | ChannelMsg::ExtendedData { data, .. }) => {
                    for &byte in data.iter() {
                        if byte == b'\n' || byte == b'\r' {
                            if let Some(url) = endpoint(&pending) {
                                urls.send_replace(vec![url]);
                                ready = true;
                            }
                            pending.clear();
                        } else {
                            ensure!(pending.len() < 16384, "Invalid tunnel announcement.");
                            pending.push(byte);
                        }
                    }
                }
                None | Some(ChannelMsg::Close | ChannelMsg::Eof | ChannelMsg::ExitStatus { .. }) => bail!("Tunnel disconnected. Start again for a new URL."),
                _ => {}
            },
            channel = connections.recv(), if ready => {
                let channel = channel.context("Tunnel disconnected.")?;
                if serving.len() < 64 {
                    // Serve only the guest router, never a TCP destination chosen by the peer.
                    let service = TowerToHyperService::new(router.clone());
                    serving.spawn(async move {
                        let _ = hyper::server::conn::http1::Builder::new()
                            .timer(hyper_util::rt::TokioTimer::new())
                            .header_read_timeout(Duration::from_secs(30))
                            .serve_connection(TokioIo::new(channel.into_stream()), service)
                            .await;
                    });
                }
            },
            _ = serving.join_next(), if !serving.is_empty() => {}
        }
    }
}

#[cfg(test)]
mod tests;
