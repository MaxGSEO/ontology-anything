//! `scripts/release.sh` in a throwaway clone (mission 122 counterexample): a SemVer
//! pre-release (`0.2.0-rc.1`) is carried through to a commit and an annotated tag, with
//! the `oa-convert` requirement pinned to the full pre-release version, and a run that
//! fails part-way leaves no edited file behind.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn sh(dir: &Path, cmd: &str, args: &[&str]) -> Output {
    Command::new(cmd)
        .args(args)
        .current_dir(dir)
        .env("GIT_AUTHOR_NAME", "release-test")
        .env("GIT_AUTHOR_EMAIL", "release-test@example.invalid")
        .env("GIT_COMMITTER_NAME", "release-test")
        .env("GIT_COMMITTER_EMAIL", "release-test@example.invalid")
        .output()
        .unwrap()
}

fn ok(dir: &Path, cmd: &str, args: &[&str]) -> String {
    let o = sh(dir, cmd, args);
    assert!(
        o.status.success(),
        "{cmd} {args:?}: {}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8_lossy(&o.stdout).to_string()
}

/// A clone of this checkout with the working copy's release script and manifests.
fn clone(name: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dir = std::env::temp_dir().join(format!("oa-release-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    ok(
        root,
        "git",
        &["clone", "-q", "--no-hardlinks", ".", dir.to_str().unwrap()],
    );
    for f in [
        "scripts/release.sh",
        "Cargo.toml",
        "Cargo.lock",
        "crates/oa-convert/Cargo.toml",
        "crates/oa-charset/Cargo.toml",
        "crates/oa-names/Cargo.toml",
        "crates/oa-names/src/lib.rs",
        ".claude-plugin/plugin.json",
        "CHANGELOG.md",
        "CITATION.cff",
        "README.md",
    ] {
        std::fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
        std::fs::copy(root.join(f), dir.join(f)).unwrap();
    }
    ok(&dir, "git", &["add", "-A"]);
    let _ = sh(&dir, "git", &["commit", "-q", "-m", "test: working copy"]);
    dir
}

#[test]
fn prerelease_is_tagged_with_a_matching_dependency() {
    let dir = clone("rc");
    let out = sh(&dir, "bash", &["scripts/release.sh", "0.9.0-rc.1"]);
    assert!(
        out.status.success(),
        "release.sh 0.9.0-rc.1: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    ok(
        &dir,
        "git",
        &["rev-parse", "-q", "--verify", "refs/tags/v0.9.0-rc.1"],
    );
    let cargo = std::fs::read_to_string(dir.join("Cargo.toml")).unwrap();
    assert!(
        cargo.contains(r#"path = "crates/oa-convert", version = "0.9.0-rc.1""#),
        "{cargo}"
    );
    assert!(
        cargo.contains(r#"path = "crates/oa-charset", version = "0.9.0-rc.1""#),
        "{cargo}"
    );
    let convert = std::fs::read_to_string(dir.join("crates/oa-convert/Cargo.toml")).unwrap();
    assert!(
        convert.contains(r#"path = "../oa-charset", version = "0.9.0-rc.1""#),
        "{convert}"
    );
    let charset = std::fs::read_to_string(dir.join("crates/oa-charset/Cargo.toml")).unwrap();
    assert!(charset.contains("version = \"0.9.0-rc.1\""), "{charset}");
    // A crate added under crates/ moves with the release without editing the script.
    let names = std::fs::read_to_string(dir.join("crates/oa-names/Cargo.toml")).unwrap();
    assert!(names.contains("version = \"0.9.0-rc.1\""), "{names}");
    assert!(
        convert.contains(r#"path = "../oa-names", version = "0.9.0-rc.1""#),
        "{convert}"
    );
    assert_eq!(ok(&dir, "git", &["status", "--porcelain"]), "");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn failed_release_leaves_the_tree_clean() {
    let dir = clone("fail");
    // A section for the version already exists: the script stops after editing the
    // manifests, and must put them back.
    let log = dir.join("CHANGELOG.md");
    let text = std::fs::read_to_string(&log).unwrap();
    std::fs::write(
        &log,
        text.replacen(
            "## [Unreleased]",
            "## [Unreleased]\n\n## [0.9.1] - 2026-01-01",
            1,
        ),
    )
    .unwrap();
    ok(
        &dir,
        "git",
        &["commit", "-q", "-am", "test: existing section"],
    );
    let out = sh(&dir, "bash", &["scripts/release.sh", "0.9.1"]);
    assert!(!out.status.success());
    assert_eq!(ok(&dir, "git", &["status", "--porcelain"]), "");
    assert!(!sh(
        &dir,
        "git",
        &["rev-parse", "-q", "--verify", "refs/tags/v0.9.1"]
    )
    .status
    .success());
    std::fs::remove_dir_all(&dir).ok();
}
