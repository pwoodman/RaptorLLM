use axum::{
    body::Body,
    http::{Request, StatusCode},
    Router,
};
use http_body_util::BodyExt;
use raptor_server::{build_router, AppState, ServerConfig};
use serde_json::{json, Value};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};
use tower::ServiceExt;

async fn admin(router: &Router, key: &str, body: Value, expected: StatusCode) -> Value {
    let request = Request::builder()
        .uri("/v1/raptor/sharing")
        .method(if body.is_null() { "GET" } else { "POST" })
        .header("host", "localhost")
        .header("x-api-key", key)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let reply = router.clone().oneshot(request).await.unwrap();
    assert_eq!(reply.status(), expected);
    let bytes = reply.into_body().collect().await.unwrap().to_bytes();
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(!text.contains("test-secret"));
    serde_json::from_slice(&bytes).unwrap()
}

async fn guest(port: u16, path: &str, headers: &str, expected: u16) -> String {
    let mut sock = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    let method = if path.contains("completions") { "POST" } else { "GET" };
    sock.write_all(format!("{method} {path} HTTP/1.1\r\nHost: chat.example.org\r\nConnection: close\r\n{headers}\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut reply = String::new();
    sock.read_to_string(&mut reply).await.unwrap();
    assert!(
        reply.starts_with(&format!("HTTP/1.1 {expected} ")),
        "{path}: {:?}",
        reply.lines().next()
    );
    reply
}

#[tokio::test]
async fn guest_access_is_separate_revocable_and_explicit() {
    use StatusCode as S;
    let cfg = ServerConfig {
        history_dir: None,
        models_dirs: vec![std::env::temp_dir().join(uuid::Uuid::new_v4().to_string())],
        api_key: Some("admin".into()),
        additional_api_keys: vec!["admin2".into()],
        allow_remote_host: false,
        ..Default::default()
    };
    let st = AppState::new(cfg.clone());
    let app = build_router(st.clone());
    let open = json!({"action":"start","lan":false,"port":0,"open":true,"keys":[]});
    admin(&app, "test-secret", open.clone(), S::UNAUTHORIZED).await;
    assert_eq!(admin(&app, "admin", Value::Null, S::OK).await["running"], false);
    let mut start = open.clone();
    start["open"] = json!(false);
    admin(&app, "admin", start.clone(), S::BAD_REQUEST).await;
    start["keys"] = json!([{"label":"A","secret":" "}]);
    admin(&app, "admin", start.clone(), S::BAD_REQUEST).await;
    let a = json!({"label":"A","secret":"test-secret"});
    start["keys"] = json!([a]);
    let details = admin(&app, "admin2", start, S::OK).await;
    let port = details["port"].as_u64().unwrap() as u16;
    let models = "/v1/models";
    let bearer = "Authorization: Bearer test-secret";
    let header = "x-api-key: test-secret-2";
    guest(port, "/", "", 401).await;
    guest(port, "/", bearer, 404).await;
    guest(port, models, "", 401).await;
    guest(port, models, "x-api-key: admin", 401).await;
    guest(port, "/v1/chat/completions", "", 401).await;
    guest(port, models, bearer, 200).await;
    guest(port, models, header, 401).await;
    for path in [
        "/metrics",
        "/ui",
        "/v1/raptor/chats",
        "/v1/raptor/sharing",
        "/v1/raptor/hf/downloads",
        "/v1/raptor/traces",
        "/v1/raptor/context",
        "/v1/raptor/chat/estimate",
    ] {
        guest(port, path, bearer, 404).await;
    }
    let revoke = json!({"action":"revoke","id":details["keys"][0]["id"]});
    admin(&app, "admin", revoke.clone(), S::CONFLICT).await;
    admin(&app, "admin", json!({"action":"add","key":a}), S::BAD_REQUEST).await;
    admin(
        &app,
        "admin",
        json!({"action":"add","key":{"label":"B","secret":"test-secret-2"}}),
        S::OK,
    )
    .await;
    guest(port, models, bearer, 200).await;
    guest(port, models, header, 200).await;
    admin(&app, "admin", revoke, S::OK).await;
    guest(port, models, bearer, 401).await;
    guest(port, models, header, 200).await;
    admin(&app, "admin", json!({"action":"stop"}), S::OK).await;
    assert!(TcpStream::connect(("127.0.0.1", port)).await.is_err());
    let details = admin(&app, "admin", open.clone(), S::OK).await;
    let port = details["port"].as_u64().unwrap() as u16;
    guest(port, models, "Origin: https://chat.example.org", 200).await;
    guest(port, models, "Origin: https://other.example.org", 403).await;
    admin(&app, "admin", json!({"action":"add","key":a}), S::OK).await;
    guest(port, models, "", 401).await;
    st.shutdown().await;
    let remote = build_router(AppState::new(ServerConfig {
        allow_remote_host: true,
        ..cfg
    }));
    admin(&remote, "admin", open, S::FORBIDDEN).await;
}
