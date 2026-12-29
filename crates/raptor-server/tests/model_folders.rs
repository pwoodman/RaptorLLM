//! Exercises the real HTTP router in memory. All paths point to a temporary, empty library.
use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use raptor_server::{build_router, AppState, ServerConfig};
use serde_json::{json, Value};
use tower::ServiceExt;

async fn call(app: &axum::Router, path: &str, payload: Option<Value>) -> (StatusCode, Value) {
    let req = Request::builder()
        .uri(path)
        .method(if payload.is_some() { "POST" } else { "GET" })
        .header("host", "127.0.0.1")
        .header("content-type", "application/json")
        .body(Body::from(payload.map(|data| data.to_string()).unwrap_or_default()))
        .unwrap();
    let response = app.clone().oneshot(req).await.unwrap();
    let code = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (code, serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
async fn choose_restart_reset_and_restore_original_job_destination() {
    let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
    let base = root.join("models");
    let custom = root.join("second drive");
    let cfg = ServerConfig {
        history_dir: None,
        models_dirs: vec![base.clone()],
        presets_path: base.join("models-preset.ini"),
        api_key: None,
        allow_remote_host: false,
        ..Default::default()
    };
    let build = || build_router(AppState::new(cfg.clone()));
    let folders = "/v1/raptor/folders";
    let jobs = "/v1/raptor/hf/downloads";
    let app = build();
    assert_eq!(call(&app, jobs, None).await.1["models_dir"], json!(base));
    assert_eq!(
        call(&app, folders, Some(json!({"path": "relative"}))).await.0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(call(&app, folders, Some(json!({"path": custom}))).await.0, StatusCode::OK);
    assert_eq!(raptor_server::model_destination(base.clone()), custom);
    let app = build();
    assert_eq!(call(&app, jobs, None).await.1["models_dir"], json!(custom));
    let stale = json!({"repo":"owner/repo","files":["example.gguf"],"expected_dir":base});
    let (code, error) = call(&app, "/v1/raptor/hf/download", Some(stale)).await;
    assert_eq!(code, StatusCode::BAD_REQUEST);
    assert!(error["error"]["message"].as_str().unwrap().contains("folder changed"));
    let saved = json!({"jobs":[
        {"id":1,"repo":"owner/repo","models_dir":custom,"state":"queued","files":[{"name":"example.gguf","size":99}]},
        {"id":2,"repo":"owner/repo","models_dir":root,"state":"queued","files":[{"name":"example.gguf","size":99}]}
    ]});
    std::fs::write(base.join(".raptor-downloads.json"), saved.to_string()).unwrap();
    assert_eq!(call(&app, folders, Some(json!({"path": ""}))).await.0, StatusCode::OK);
    let app = build();
    let queue = call(&app, jobs, None).await.1;
    assert_eq!(queue["models_dir"], json!(base));
    assert_eq!(queue["downloads"].as_array().unwrap().len(), 1);
    assert_eq!(queue["downloads"][0]["models_dir"], json!(custom));
    assert_eq!(queue["downloads"][0]["state"], "interrupted");
    let library = "/v1/raptor/folders/library";
    let browse = "/v1/raptor/folders/browse";
    let other = root.join("My existing files");
    std::fs::create_dir_all(other.join("Nested")).unwrap();
    std::fs::write(other.join("private.txt"), "hidden").unwrap();
    std::fs::write(other.join("dummy.GGUF"), b"not a real model").unwrap();
    let (code, listing) = call(&app, browse, Some(json!({"path":other}))).await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(listing["parent"], json!(root));
    assert_eq!(listing["dirs"], json!(["Nested"]));
    assert_eq!(listing["files"], json!(["dummy.GGUF"]));
    assert_eq!(
        call(&app, browse, Some(json!({"path":"relative"}))).await.0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        call(&app, browse, Some(json!({"path":other.join("..")}))).await.0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        call(&app, library, Some(json!({"path":root.join("missing")}))).await.0,
        StatusCode::BAD_REQUEST
    );
    // Synthetic GGUF v3 headers only, with zero tensors and no model weights.
    let mut header = [0u8; 32];
    header[..4].copy_from_slice(b"GGUF");
    header[4] = 3;
    let deep = other.join("Nested/owner/repo/snapshots/revision/quant");
    std::fs::create_dir_all(&deep).unwrap();
    std::fs::write(other.join("direct.GGUF"), header).unwrap();
    std::fs::write(deep.join("deep.gguf"), header).unwrap();
    std::fs::write(deep.join("mmproj-fixture.gguf"), header).unwrap();
    std::fs::write(deep.join("ignored.gguf.part"), header).unwrap();
    std::fs::write(deep.join("shard-00002-of-00002.gguf"), header).unwrap();
    for _ in 0..2 {
        assert_eq!(call(&app, library, Some(json!({"path":other}))).await.1["count"], json!(2));
    }
    let app = build();
    assert_eq!(call(&app, library, None).await.1["issues"].as_array().unwrap().len(), 2);
    let models = call(&app, "/v1/raptor/status", None).await.1;
    assert_eq!(models["models"].as_array().unwrap().len(), 3);
    assert_eq!(models["models"][0]["id"], "direct");
    assert_eq!(
        std::path::Path::new(models["models"][1]["path"].as_str().unwrap()),
        deep.join("deep.gguf")
    );
    assert_eq!(models["models"][2]["is_mmproj"], true);
    let listing = call(&app, jobs, None).await.1;
    assert_eq!(listing["library"], json!([other]));
    assert_eq!(listing["models_dir"], json!(base));
    std::fs::write(deep.join("added.gguf"), header).unwrap();
    assert_eq!(call(&app, library, Some(json!({}))).await.1["count"], json!(3));
    assert_eq!(call(&app, folders, Some(json!({"path":deep}))).await.1["count"], json!(3));
    assert_eq!(call(&app, folders, Some(json!({"path":""}))).await.1["count"], json!(3));
    assert_eq!(
        call(&app, library, Some(json!({"path":other,"remove":true}))).await.0,
        StatusCode::OK
    );
    assert_eq!(call(&build(), jobs, None).await.1["library"], json!([]));
    assert!(other.join("dummy.GGUF").is_file());
    let remote = build_router(AppState::new(ServerConfig {
        allow_remote_host: true,
        ..cfg
    }));
    assert_eq!(
        call(&remote, folders, Some(json!({"path":custom}))).await.0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        call(&remote, "/v1/raptor/folders/browse", Some(json!({}))).await.0,
        StatusCode::FORBIDDEN
    );
    assert_eq!(call(&remote, library, Some(json!({"path":other}))).await.0, StatusCode::BAD_REQUEST);
    std::fs::remove_dir_all(root).unwrap();
}
