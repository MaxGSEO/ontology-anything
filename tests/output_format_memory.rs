//! Swapping the output format does not swap the memory bill: 20,000 JSONL rows read
//! without a model peak at most 1.3x the memory of the same run written as a property
//! graph, in every format. Each format runs in its own child process and its peak is read
//! from that child's own `wait4` rusage (`getrusage(RUSAGE_CHILDREN)` keeps only the
//! largest child, so it cannot tell formats apart). A ratio within one build, so it holds
//! for debug and release alike. No network, no key.

use std::fmt::Write as _;
use std::path::Path;

use ontology_engine::schema::OutputFormat;

/// 20,000 orders in 50 cities, one JSON object a line, about 2 MB.
fn orders_jsonl() -> String {
    let mut s = String::with_capacity(2_200_000);
    for i in 1..=20_000u32 {
        let _ = writeln!(
            s,
            r#"{{"order_id": {i}, "customer": "Cust {i}", "city": "City {}", "amount": {}.5, "date": "2026-{:02}-{:02}"}}"#,
            i % 50,
            (i * 37) % 1000,
            i % 12 + 1,
            i % 28 + 1
        );
    }
    s
}

/// Runs one extraction in a child and returns its own peak resident memory in bytes.
#[cfg(unix)]
fn peak_rss_of_run(dir: &Path, format: &str, out: &str) -> u64 {
    use std::os::unix::process::ExitStatusExt;
    use std::process::{Command, ExitStatus, Stdio};

    let child = Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .current_dir(dir)
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("ONTOLOGY_CONFIG")
        .env_remove("ONTOLOGY_DEFAULT_STRATEGY")
        .env_remove("RUST_LOG")
        .args([
            "extract",
            "orders.jsonl",
            "--offline",
            "-f",
            format,
            "-o",
            out,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("binary runs");
    let pid = child.id() as libc::pid_t;
    let mut status: libc::c_int = 0;
    // SAFETY: wait4 reaps this child once and fills a zeroed, correctly sized rusage.
    let ru = unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        let got = libc::wait4(pid, &mut status, 0, &mut ru);
        assert_eq!(
            got,
            pid,
            "wait4 failed: {}",
            std::io::Error::last_os_error()
        );
        ru
    };
    // Reaped above; dropping the handle does not wait again.
    drop(child);
    let status = ExitStatus::from_raw(status);
    assert!(status.success(), "{format}: {status}");
    let v = ru.ru_maxrss.max(0) as u64;
    // macOS reports bytes, Linux kilobytes.
    if cfg!(target_os = "macos") {
        v
    } else {
        v * 1024
    }
}

#[cfg(unix)]
#[test]
fn every_output_format_peaks_near_the_property_graph() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("orders.jsonl"), orders_jsonl()).unwrap();
    // A freshly built binary is paged in on its first start; that is not this run.
    let warm = std::process::Command::new(env!("CARGO_BIN_EXE_ontology-anything"))
        .arg("--version")
        .output()
        .unwrap();
    assert!(warm.status.success());

    let mut peaks: Vec<(OutputFormat, u64)> = Vec::new();
    for format in OutputFormat::ALL {
        let out = format!("out.{}", format.as_str());
        let peak = peak_rss_of_run(dir.path(), format.as_str(), &out);
        let path = dir.path().join(&out);
        let written = if path.is_dir() {
            std::fs::read_dir(&path)
                .unwrap()
                .map(|e| e.unwrap().metadata().unwrap().len())
                .sum()
        } else {
            std::fs::metadata(&path).unwrap().len()
        };
        assert!(written > 1_000_000, "{}: {written} bytes", format.as_str());
        // Straight to stderr, past libtest's capture: seven runs on a busy machine take
        // minutes, and a line per run shows the test is moving and what each format used.
        let _ = std::io::Write::write_all(
            &mut std::io::stderr(),
            format!(
                "output_format_memory: {:<18} peak RSS {:>5} MB, output {:>4} MB\n",
                format.as_str(),
                peak / (1 << 20),
                written / (1 << 20)
            )
            .as_bytes(),
        );
        peaks.push((format, peak));
    }
    let base = peaks
        .iter()
        .find(|(f, _)| *f == OutputFormat::PropertyGraph)
        .map(|(_, p)| *p)
        .unwrap();
    for (format, peak) in &peaks {
        let ratio = *peak as f64 / base as f64;
        assert!(
            ratio <= 1.3,
            "{} peaks at {} MB, {ratio:.2}x property_graph's {} MB (limit 1.3x)",
            format.as_str(),
            peak / (1 << 20),
            base / (1 << 20)
        );
    }
}
