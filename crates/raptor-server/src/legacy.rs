//! Temporary 2.0 compatibility for legacy configuration and admin routes.
use axum::{extract::Request, middleware::Next, response::Response};
use std::path::{Path, PathBuf};
use std::sync::Once;

static ROUTE_WARNING: Once = Once::new();
static HEADER_WARNING: Once = Once::new();

pub(crate) fn add_model_alias(model: &mut serde_json::Value) {
    if let Some(metadata) = model.get("raptor").cloned() {
        model["ocak"] = metadata;
    }
}

const PROFILE_NAMES: [(&str, &str); 3] = [
    (".ocak-chats", ".raptor-chats"),
    (".ocak-attachments", ".raptor-attachments"),
    (".ocak-downloads.json", ".raptor-downloads.json"),
];

/// Migrate only when a destination does not already exist. Warnings include
/// both paths so the desktop can display conflicts without merging data.
pub fn migrate_profile(root: &Path) -> Vec<String> {
    let mut warnings = Vec::new();
    for (old, new) in PROFILE_NAMES {
        let source = root.join(old);
        let destination = root.join(new);
        if !source.exists() {
            continue;
        }
        match rename_no_replace(&source, &destination) {
            Ok(()) => {
                let marker = root.join(format!(".raptorllm-migrated-{}", new.trim_start_matches('.')));
                match std::fs::OpenOptions::new().write(true).create_new(true).open(&marker) {
                    Ok(_) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(error) => {
                        let message = format!(
                            "Profile moved to {}, but marker {} could not be written: {error}",
                            destination.display(),
                            marker.display()
                        );
                        tracing::warn!("{message}");
                        warnings.push(message);
                    }
                }
            }
            Err(error) => {
                let message = format!("Profile data kept at {} and {}: {error}", source.display(), destination.display());
                tracing::warn!("{message}");
                warnings.push(message);
            }
        }
    }
    warnings
}

/// If a migration failed, continue using the old location rather than silently
/// creating a new, empty profile.
pub(crate) fn profile_path(root: &Path, new: &str) -> PathBuf {
    let destination = root.join(new);
    if !destination.exists() {
        if let Some((old, _)) = PROFILE_NAMES.iter().find(|(_, current)| *current == new) {
            let source = root.join(old);
            if source.exists() {
                return source;
            }
        }
    }
    destination
}

#[cfg(target_os = "linux")]
fn rename_no_replace(source: &Path, destination: &Path) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    let source =
        std::ffi::CString::new(source.as_os_str().as_bytes()).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let destination =
        std::ffi::CString::new(destination.as_os_str().as_bytes()).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let result = unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            source.as_ptr(),
            libc::AT_FDCWD,
            destination.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(windows)]
fn rename_no_replace(source: &Path, destination: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::MoveFileW;
    let source: Vec<u16> = source.as_os_str().encode_wide().chain(Some(0)).collect();
    let destination: Vec<u16> = destination.as_os_str().encode_wide().chain(Some(0)).collect();
    if unsafe { MoveFileW(source.as_ptr(), destination.as_ptr()) } != 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
fn rename_no_replace(_: &Path, _: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "Safe profile migration is unavailable",
    ))
}

/// Call from the executable before starting threads or reading configuration.
pub fn migrate_env() {
    let copies = env_copies(std::env::vars_os(), |key| std::env::var_os(key).is_some());
    for (key, value) in &copies {
        std::env::set_var(key, value);
    }
    if !copies.is_empty() {
        eprintln!("Deprecated environment settings were copied to the RAPTOR_ prefix for this process.");
    }
}

fn env_copies(
    vars: impl Iterator<Item = (std::ffi::OsString, std::ffi::OsString)>,
    is_set: impl Fn(&str) -> bool,
) -> Vec<(String, std::ffi::OsString)> {
    let mut copies = Vec::new();
    for (key, value) in vars {
        let Some(key) = key.to_str() else { continue };
        #[cfg(windows)]
        let suffix = key
            .get(..5)
            .filter(|prefix| prefix.eq_ignore_ascii_case("OCAK_"))
            .and_then(|_| key.get(5..));
        #[cfg(not(windows))]
        let suffix = key.strip_prefix("OCAK_");
        let Some(suffix) = suffix else { continue };
        let replacement = format!("RAPTOR_{suffix}");
        if !is_set(&replacement) {
            copies.push((replacement, value));
        }
    }
    copies
}

pub(crate) async fn rewrite_route(mut request: Request, next: Next) -> Response {
    if !request.headers().contains_key("x-raptor-tier") {
        if let Some(value) = request.headers().get("x-ocak-tier").cloned() {
            HEADER_WARNING.call_once(|| tracing::warn!("Deprecated fleet header used"));
            request.headers_mut().insert("x-raptor-tier", value);
        }
    }
    let path = request.uri().path();
    if path == "/v1/ocak" || path.starts_with("/v1/ocak/") {
        ROUTE_WARNING.call_once(|| tracing::warn!("Deprecated administrative route prefix used"));
        let suffix = &path["/v1/ocak".len()..];
        let query = request.uri().query().map(|q| format!("?{q}")).unwrap_or_default();
        let mut parts = request.uri().clone().into_parts();
        if let Ok(path_and_query) = format!("/v1/raptor{suffix}{query}").parse() {
            parts.path_and_query = Some(path_and_query);
            if let Ok(uri) = axum::http::Uri::from_parts(parts) {
                *request.uri_mut() = uri;
            }
        }
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request, routing::get, Router};
    use tower::{Layer, ServiceExt};

    #[test]
    fn profiles_preserve_old_new_and_conflicting_locations() {
        for (old, new) in PROFILE_NAMES {
            let root = tempfile::tempdir().unwrap();
            let old_path = root.path().join(old);
            let new_path = root.path().join(new);
            let is_directory = !old.ends_with(".json");
            if is_directory {
                std::fs::create_dir(&old_path).unwrap();
            }
            let old_content = if is_directory { old_path.join("item") } else { old_path.clone() };
            std::fs::write(&old_content, "old").unwrap();
            assert_eq!(profile_path(root.path(), new), old_path);
            assert!(migrate_profile(root.path()).is_empty());
            assert!(!old_path.exists());
            let new_content = if is_directory { new_path.join("item") } else { new_path.clone() };
            assert_eq!(std::fs::read_to_string(&new_content).unwrap(), "old");
            assert!(root
                .path()
                .join(format!(".raptorllm-migrated-{}", new.trim_start_matches('.')))
                .exists());
            assert!(migrate_profile(root.path()).is_empty());
            if is_directory {
                std::fs::create_dir(&old_path).unwrap();
            }
            std::fs::write(&old_content, "other").unwrap();
            assert_eq!(migrate_profile(root.path()).len(), 1);
            assert_eq!(std::fs::read_to_string(&old_content).unwrap(), "other");
            assert_eq!(std::fs::read_to_string(&new_content).unwrap(), "old");
            assert_eq!(profile_path(root.path(), new), new_path);
        }
    }

    #[tokio::test]
    async fn alias_rewrites_before_routing_and_preserves_query() {
        let routes = Router::new().route(
            "/v1/raptor/status",
            get(|uri: axum::http::Uri| async move { uri.query().unwrap_or("").to_owned() }),
        );
        let app = Router::new().fallback_service(axum::middleware::from_fn(rewrite_route).layer(routes));
        for path in ["/v1/ocak/status?x=1", "/v1/raptor/status?x=1"] {
            let response = app
                .clone()
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), axum::http::StatusCode::OK);
            let body = axum::body::to_bytes(response.into_body(), 64).await.unwrap();
            assert_eq!(&body[..], b"x=1");
        }
    }

    #[tokio::test]
    async fn canonical_fleet_header_wins() {
        let routes = Router::new().route(
            "/v1/chat/completions",
            get(|headers: axum::http::HeaderMap| async move {
                headers.get("x-raptor-tier").and_then(|v| v.to_str().ok()).unwrap_or("").to_owned()
            }),
        );
        let app = Router::new().fallback_service(axum::middleware::from_fn(rewrite_route).layer(routes));
        for (canonical, expected) in [(None, "fleet"), (Some("local"), "local")] {
            let mut request = Request::builder().uri("/v1/chat/completions").header("x-ocak-tier", "fleet");
            if let Some(value) = canonical {
                request = request.header("x-raptor-tier", value);
            }
            let response = app.clone().oneshot(request.body(Body::empty()).unwrap()).await.unwrap();
            let body = axum::body::to_bytes(response.into_body(), 64).await.unwrap();
            assert_eq!(&body[..], expected.as_bytes());
        }
    }

    #[test]
    fn model_metadata_alias_preserves_values() {
        let mut model = serde_json::json!({"raptor": {"max_ctx": 8192}});
        add_model_alias(&mut model);
        assert_eq!(model["ocak"], model["raptor"]);
    }

    #[test]
    fn env_copy_respects_new_values_without_mutating_process_environment() {
        let vars = vec![("OCAK_A".into(), "old".into()), ("OCAK_B".into(), "old-b".into())];
        let copies = env_copies(vars.into_iter(), |key| key == "RAPTOR_A");
        assert_eq!(copies, vec![("RAPTOR_B".into(), "old-b".into())]);
        assert!(env_copies(std::iter::empty(), |_| false).is_empty());
    }

    #[test]
    fn env_copy_obeys_platform_case_rules() {
        let vars = vec![("ocak_Models_Dir".into(), "old".into())];
        let copies = env_copies(vars.clone().into_iter(), |_| false);
        #[cfg(windows)]
        {
            assert_eq!(copies, vec![("RAPTOR_Models_Dir".into(), "old".into())]);
            assert!(env_copies(vars.into_iter(), |key| key.eq_ignore_ascii_case("raptor_models_dir")).is_empty());
        }
        #[cfg(not(windows))]
        {
            assert!(copies.is_empty());
            assert!(env_copies(vars.into_iter(), |_| false).is_empty());
        }
    }
}
