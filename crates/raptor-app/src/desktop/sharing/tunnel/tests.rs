use super::*;
use raptor_server::{AppState, ServerConfig};
use russh::{
    keys::{Algorithm, PrivateKey},
    server, ChannelId,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    time::timeout,
};

struct Relay;

impl server::Handler for Relay {
    type Error = russh::Error;

    async fn auth_none(&mut self, user: &str) -> Result<server::Auth, Self::Error> {
        assert_eq!(user, "nokey");
        Ok(server::Auth::Accept)
    }

    async fn channel_open_session(
        &mut self,
        _: Channel<server::Msg>,
        reply: server::ChannelOpenHandle,
        _: &mut server::Session,
    ) -> Result<(), Self::Error> {
        reply.accept().await;
        Ok(())
    }

    async fn tcpip_forward(&mut self, address: &str, port: &mut u32, _: &mut server::Session) -> Result<bool, Self::Error> {
        Ok(address == "localhost" && *port == 80)
    }

    async fn exec_request(&mut self, id: ChannelId, command: &[u8], session: &mut server::Session) -> Result<(), Self::Error> {
        assert_eq!(command, b"--inject-http-proxy-headers");
        session.channel_success(id)?;
        session.data(id, "example.app.lhr.life tunneled with tls termination, https://example.app.")?;
        session.data(id, "lhr.life\r\n")?;
        Ok(())
    }
}

#[test]
fn parse_only_provider_domains() {
    assert_eq!(
        endpoint(b"connected: https://demo.lhr.life\x1b[0m").unwrap(),
        "https://demo.lhr.life/v1"
    );
    for text in [
        "http://demo.lhr.life",
        "https://demo.lhr.life.example",
        "https://admin.localhost.run",
        "https://bad@example.lhr.life",
    ] {
        assert!(endpoint(text.as_bytes()).is_none());
    }
}

async fn request(relay: &server::Handle, path: &str, headers: &str, status: u16) {
    let mut socket = relay
        .channel_open_forwarded_tcpip("localhost", 80, "127.0.0.1", 1234)
        .await
        .unwrap()
        .into_stream();
    socket
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: example.lhr.life\r\nConnection: close\r\n{headers}\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut response = String::new();
    socket.read_to_string(&mut response).await.unwrap();
    assert!(
        response.starts_with(&format!("HTTP/1.1 {status} ")),
        "{:?}",
        response.lines().next()
    );
    assert!(!response.contains("test-secret"));
}

#[tokio::test]
async fn encrypted_forwarding_is_guest_only_and_revocable() {
    timeout(Duration::from_secs(12), async {
        let dir = tempfile::tempdir().unwrap();
        let state = AppState::new(ServerConfig {
            models_dirs: vec![dir.path().join("models")],
            history_dir: None,
            allow_remote_host: false,
            ..Default::default()
        });
        let (keys, rx) = watch::channel(vec!["test-secret".into()]);
        let router = state.desktop_guest_router(rx, true).unwrap();
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, mut urls) = watch::channel(Vec::new());
        let task = tokio::spawn(run(("127.0.0.1", port), dir.path().into(), router, tx));
        let mut config = server::Config::default();
        config.keys.push(PrivateKey::random(&mut rand::rng(), Algorithm::Ed25519).unwrap());
        let session = server::run_stream(config.into(), listener.accept().await.unwrap().0, Relay)
            .await
            .unwrap();
        urls.changed().await.unwrap();
        assert_eq!(urls.borrow()[0], "https://example.app.lhr.life/v1");
        let relay = session.handle();
        let secure = "X-Forwarded-Proto: https";
        let bearer = "X-Forwarded-Proto: https\r\nAuthorization: Bearer test-secret";
        let path = "/v1/models";
        request(&relay, path, "X-Forwarded-Proto: http\r\nx-api-key: test-secret", 403).await;
        request(&relay, path, secure, 401).await;
        request(&relay, path, bearer, 200).await;
        request(&relay, "/v1/raptor/sharing", bearer, 404).await;
        request(&relay, "/v1/raptor/chats", bearer, 404).await;
        keys.send_replace(vec!["replacement".into()]);
        request(&relay, path, bearer, 401).await;
        request(&relay, path, "X-Forwarded-Proto: https\r\nx-api-key: replacement", 200).await;
        keys.send_replace(Vec::new());
        request(&relay, path, secure, 401).await;
        drop(keys);
        request(&relay, path, bearer, 403).await;
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        let _ = session.await;
        let mut proxy = Proxy {
            pin: dir.path().join("localhost.run.hostkey"),
            incoming: mpsc::channel(1).0,
        };
        let different = PrivateKey::random(&mut rand::rng(), Algorithm::Ed25519).unwrap();
        let presented = PublicKeyOrCertificate::PublicKey {
            key: different.public_key().clone(),
            hash_alg: None,
        };
        assert!(client::Handler::check_server_key(&mut proxy, &presented).await.is_err());
    })
    .await
    .expect("relay or shutdown stalled");
}
