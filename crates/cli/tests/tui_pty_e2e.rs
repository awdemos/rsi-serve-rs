//! M2-B T3 e2e: TUI loop-mode keypress handling under a REAL pty.
//!
//! Upstream gui.py:345-355: `q`/`Q`/ctrl-C print the detached line and
//! exit 0 (`_poll_keypress` needs cbreak stdin, so a pipe is not enough —
//! `script(1)` provides the pty). Upstream has no arrow-key handling;
//! `l`/`L` is the language toggle (a documented no-op stub in this port —
//! no i18n layer yet). Skips cleanly when `script` is unavailable.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!("rsi-tui-pty-{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn rsi_serve() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rsi-serve"))
}

fn script_available() -> bool {
    Command::new("script")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Boot `rsi-serve tui` under `script` (a pty), let it render, send one
/// key, then assert the detach contract: upstream message + exit 0.
#[test]
fn tui_loop_detaches_on_q_and_ctrl_c() {
    if !script_available() {
        eprintln!("skip: script(1) unavailable — key loop covered by unit tests");
        return;
    }
    let tmp = TempDir::new("detach");
    // A finalized board + runs/latest via the demo writer.
    let demo = rsi_serve()
        .args(["demo", "--once"])
        .current_dir(tmp.path())
        .output()
        .expect("spawn demo");
    assert!(demo.status.success(), "demo must seed the board");

    let bin = env!("CARGO_BIN_EXE_rsi-serve");
    for (label, key) in [("q", "q".as_bytes()), ("ctrl-c", &[0x03u8][..])] {
        let mut child = Command::new("script")
            .args(["-qec", &format!("{bin} tui --interval 0.2"), "/dev/null"])
            .current_dir(tmp.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn script");
        // Let the loop boot and render at least one frame, then send the
        // key; close script's stdin right after so it cannot hang.
        std::thread::sleep(Duration::from_millis(1200));
        child
            .stdin
            .as_mut()
            .expect("piped stdin")
            .write_all(key)
            .expect("write key");
        drop(child.stdin.take());
        let out = child.wait_with_output().expect("wait script");
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "tui must exit 0 on {label} (script exit {:?}): {text}",
            out.status.code()
        );
        assert!(
            text.contains("Detached rsi-serve Terminal TUI."),
            "detach line must print on {label} (proves the KEY path, not \
             stdin EOF): {text}"
        );
        assert!(
            text.contains("status"),
            "the loop must have rendered frames before the key: {text}"
        );
    }
}
