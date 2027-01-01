//! Optional, staged test fixtures only. Never search a local product library,
//! a personal profile or the current directory when a fixture is absent.
use std::path::Path;

fn isolated(path: String) -> Option<String> {
    let dir = Path::new(&path);
    (dir.is_absolute() && dir.parent().is_some() && dir.is_dir()).then_some(path)
}

pub(crate) fn root() -> Option<String> {
    std::env::var("RAPTOR_TEST_FIXTURES").ok().and_then(isolated)
}

#[test]
fn fixture_root_must_be_an_explicit_existing_directory() {
    for path in ["", ".", "..", "models", "tests/fixtures"] {
        assert!(isolated(path.to_owned()).is_none());
    }
    let manifest = env!("CARGO_MANIFEST_DIR");
    assert_eq!(isolated(manifest.to_owned()).as_deref(), Some(manifest));
    assert!(isolated(format!("{manifest}/Cargo.toml")).is_none());
}
