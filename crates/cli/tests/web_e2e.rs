//! M3 CLI-wiring e2e: `rsi-serve web` against the real binary — token
//! fail-closed refusals (env + config + blank), bad-port refusals, missing
//! board-dir refusal, and the hermetic serve loop: tempdir run dir +
//! COPIED `fixtures/board_golden.json` (never edited), loopback raw-TcpStream
//! fetches (no HTTP client crate — controller ruling, mirrors
//! crates/web/tests), `/healthz` + `/api/board` + `/` behind the bearer,
//! 401 without, SIGTERM → clean exit + `web.pid` removal, and `stop`
//! reaping the pidfile through the identity-verified leg.
//!
//! No `assert_cmd`/`tempfile` deps (mirrors daemon_e2e.rs): binary via
//! `env!("CARGO_BIN_EXE_rsi-serve")`, hand-rolled tempdir, host LLM env
//! scrubbed, private `TMPDIR` per test so parallel runs never collide.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::Value;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!("rsi-web-e2e-{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    /// Private lock root: `TMPDIR` for every child invocation resolves the
    /// accelerator lock here instead of the shared `/tmp` (daemon_e2e
    /// pattern — `web` itself takes no lease, `stop` probes it).
    fn lock_dir(&self) -> PathBuf {
        let dir = self.0.join("locks");
        fs::create_dir_all(&dir).expect("create lock dir");
        dir
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// `rsi-serve` with host LLM-API env scrubbed — same contract as
/// daemon_e2e.rs. `REDRSI_WEB_TOKEN` is set/removed explicitly per test.
fn rsi_serve() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rsi-serve"));
    for key in [
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_API_BASE",
        "REDRSI_LLM_API_BASE",
        "REDRSI_LLM_API_KEY",
        "REDRSI_LLM_MODEL",
        "ORSI_LLM_API_BASE",
        "ORSI_LLM_API_KEY",
        "ORSI_LLM_MODEL",
        "OPEN_RSI_LLM_MODEL",
        "REDRSI_WEB_TOKEN",
    ] {
        cmd.env_remove(key);
    }
    cmd
}

/// Poll `f` every 50ms until true or the timeout panics with `what`.
fn wait_until(timeout: Duration, what: &str, mut f: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if f() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("timed out after {timeout:?} waiting for {what}");
}

/// An OS-assigned free loopback port (bind :0, read, drop — the same
/// probe-bind `web` itself does before serving).
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind :0");
    listener.local_addr().unwrap().port()
}

/// Lenient readiness probe: connection refused / non-200 all report false
/// (wait_until must be able to poll BEFORE the server binds — http_get
/// panics by design once the socket is up).
fn probe_healthz(port: u16) -> bool {
    let addr = match format!("127.0.0.1:{port}").parse::<std::net::SocketAddr>() {
        Ok(a) => a,
        Err(_) => return false,
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) else {
        return false;
    };
    if stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .is_err()
    {
        return false;
    }
    if stream
        .write_all(format!("GET /healthz HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n\r\n").as_bytes())
        .is_err()
    {
        return false;
    }
    let mut buf = [0u8; 64];
    matches!(stream.read(&mut buf), Ok(n) if n > 0 && buf[..n].starts_with(b"HTTP/1.0 200"))
}

/// Raw HTTP/1.0 GET over a loopback TcpStream (crates/web/tests pattern —
/// no HTTP client crate). Returns (status, head, body). HTTP/1.0 makes the
/// server close after the response, so read-to-EOF is the body boundary.
fn http_get(port: u16, path: &str, token: Option<&str>) -> (u16, String, Vec<u8>) {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .unwrap_or_else(|e| panic!("connect 127.0.0.1:{port} {path}: {e}"));
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("read timeout");
    let mut req = format!("GET {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n");
    if let Some(token) = token {
        req.push_str(&format!("Authorization: Bearer {token}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).expect("write request");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).expect("read response");
    let split = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or(buf.len());
    let head = String::from_utf8_lossy(&buf[..split]).to_string();
    let body = buf[split + 4..].to_vec();
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    (status, head, body)
}

/// `web` process stdout/stderr sink (read back after the fact — the
/// startup line flushes before the socket accepts, so it never blocks).
struct OutSink(PathBuf);

impl OutSink {
    fn new(dir: &Path, tag: &str) -> Self {
        let path = dir.join(format!("web-{tag}.log"));
        fs::write(&path, b"").expect("seed out sink");
        Self(path)
    }

    fn text(&self) -> String {
        fs::read_to_string(&self.0).unwrap_or_default()
    }
}

/// Spawn `web --port P --run-dir R` with token env set/absent; returns the
/// child (caller reaps). cwd is the tempdir so `.redrsi.env` resolution is
/// hermetic.
fn spawn_web(
    tmp: &TempDir,
    run_dir: &Path,
    port: u16,
    token: Option<&str>,
    sink: &OutSink,
) -> Child {
    let out = fs::File::create(&sink.0).expect("open stdout sink");
    let err = out.try_clone().expect("clone stderr sink");
    let mut cmd = rsi_serve();
    cmd.current_dir(tmp.path())
        .args([
            "web",
            "--port",
            &port.to_string(),
            "--run-dir",
            run_dir.to_str().expect("utf8 run dir"),
        ])
        .env("TMPDIR", tmp.lock_dir())
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err));
    if let Some(token) = token {
        cmd.env("REDRSI_WEB_TOKEN", token);
    }
    cmd.spawn().expect("spawn rsi-serve web")
}

// SIGTERM via `kill(2)` — the cli carries no libc dep, so the test
// declares the syscall directly (same pattern as commands/mod.rs sys).
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}
const SIGTERM: i32 = 15;

fn pid_alive(pid: u32) -> bool {
    Path::new("/proc")
        .join(pid.to_string())
        .join("stat")
        .is_file()
}

/// A run dir materialized with the golden board COPIED in (fixture is
/// read-only — never edited, never moved).
fn fixture_run_dir(tmp: &TempDir, tag: &str) -> PathBuf {
    let run_dir = tmp.path().join("runs").join(tag);
    fs::create_dir_all(&run_dir).expect("run dir");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/board_golden.json");
    fs::copy(&fixture, run_dir.join("shared_board.json")).expect("copy golden board");
    fs::canonicalize(&run_dir).expect("canonical run dir")
}

/// Refusals: no token anywhere => typed fail-closed refusal, nonzero exit,
/// no pidfile, no serve. Blank env token likewise (no silent fall-through).
#[test]
fn web_refuses_missing_and_blank_token() {
    let tmp = TempDir::new("notoken");
    let run_dir = fixture_run_dir(&tmp, "r1");
    let port = free_port();

    // (a) No token at all.
    let sink = OutSink::new(tmp.path(), "none");
    let mut child = spawn_web(&tmp, &run_dir, port, None, &sink);
    let status = child.wait().expect("wait refusals");
    assert_ne!(status.code(), Some(0), "missing token must exit nonzero");
    let stderr = {
        // stderr went to the sink file for spawn_web; read it back.
        sink.text()
    };
    assert!(
        stderr.contains("REDRSI_WEB_TOKEN"),
        "refusal must name the missing token key, got: {stderr}"
    );
    assert!(
        !run_dir.join("web.pid").exists(),
        "refusal must leave no pidfile"
    );
    // The port was never bound: a plain connect fails.
    assert!(
        TcpStream::connect(("127.0.0.1", port)).is_err(),
        "refusal must not open a socket"
    );

    // (b) Blank env token => same refusal (WebConfig::EmptyToken), never
    //     a silent swap to some other token source.
    let sink2 = OutSink::new(tmp.path(), "blank");
    let mut child = spawn_web(&tmp, &run_dir, port, Some("   "), &sink2);
    let status = child.wait().expect("wait blank");
    assert_ne!(status.code(), Some(0), "blank token must exit nonzero");
    let stderr = sink2.text();
    assert!(
        stderr.contains("token"),
        "blank-token refusal must mention the token, got: {stderr}"
    );
    assert!(
        !run_dir.join("web.pid").exists(),
        "blank-token refusal must leave no pidfile"
    );
}

/// The token may also come from `<cwd>/.redrsi.env` (config surface) —
/// process env wins when both are present.
#[test]
fn web_token_resolves_from_redrsi_env_config() {
    let tmp = TempDir::new("envfile");
    let run_dir = fixture_run_dir(&tmp, "r1");
    let port = free_port();
    let file_token = "file-sourced-token-9f3";
    fs::write(
        tmp.path().join(".redrsi.env"),
        format!("REDRSI_WEB_TOKEN={file_token}\n"),
    )
    .expect("write .redrsi.env");

    let sink = OutSink::new(tmp.path(), "envfile");
    let mut child = spawn_web(&tmp, &run_dir, port, None, &sink);
    wait_until(
        Duration::from_secs(15),
        "healthz from .redrsi.env token",
        || probe_healthz(port),
    );
    // File token authenticates.
    assert_eq!(http_get(port, "/api/board", Some(file_token)).0, 200);
    // Startup line reports the FILE source, never the token value.
    let text = sink.text();
    assert!(
        text.contains(".redrsi.env"),
        "startup must name the source: {text}"
    );
    assert!(
        !text.contains(file_token),
        "startup must never echo the token"
    );

    // Process env beats the file (separate run dir — the first server's
    // live web.pid would correctly refuse a double-serve otherwise).
    let run_dir2 = fixture_run_dir(&tmp, "r2");
    let port2 = free_port();
    let env_token = "env-wins-token-7a1";
    let sink2 = OutSink::new(tmp.path(), "envwins");
    let mut child2 = spawn_web(&tmp, &run_dir2, port2, Some(env_token), &sink2);
    wait_until(Duration::from_secs(15), "healthz env-wins", || {
        probe_healthz(port2)
    });
    assert_eq!(http_get(port2, "/api/board", Some(env_token)).0, 200);
    assert_eq!(
        http_get(port2, "/api/board", Some(file_token)).0,
        401,
        "file token must NOT authenticate when env wins"
    );
    let _ = unsafe { kill(child.id() as i32, SIGTERM) };
    let _ = unsafe { kill(child2.id() as i32, SIGTERM) };
    let _ = child.wait();
    let _ = child2.wait();
}

/// Bad ports fail closed before any pidfile/socket: `--port 0` is a typed
/// config refusal (exit 1); an out-of-range port is a clap usage error
/// (exit 2). No bind in either case.
#[test]
fn web_refuses_bad_ports() {
    let tmp = TempDir::new("badport");
    let run_dir = fixture_run_dir(&tmp, "r1");

    let sink = OutSink::new(tmp.path(), "zero");
    let stdout_f = fs::File::create(&sink.0).expect("stdout sink");
    let stderr_f = stdout_f.try_clone().expect("stderr sink");
    let mut cmd = rsi_serve();
    let out = cmd
        .current_dir(tmp.path())
        .args(["web", "--port", "0", "--run-dir", run_dir.to_str().unwrap()])
        .env("REDRSI_WEB_TOKEN", "t-not-used")
        .env("TMPDIR", tmp.lock_dir())
        .stdout(Stdio::from(stdout_f))
        .stderr(Stdio::from(stderr_f))
        .output()
        .expect("spawn web --port 0");
    assert_eq!(out.status.code(), Some(1), "port 0 must be a typed refusal");
    let stderr = sink.text();
    assert!(
        stderr.contains("port"),
        "port refusal must name the port: {stderr}"
    );
    assert!(
        !run_dir.join("web.pid").exists(),
        "port refusal must leave no pidfile"
    );
    drop(sink);

    // Out-of-range: clap itself rejects (exit 2, usage error).
    let mut cmd = rsi_serve();
    let out = cmd
        .current_dir(tmp.path())
        .args([
            "web",
            "--port",
            "70000",
            "--run-dir",
            run_dir.to_str().unwrap(),
        ])
        .env("TMPDIR", tmp.lock_dir())
        .output()
        .expect("spawn web --port 70000");
    assert_eq!(out.status.code(), Some(2), "clap must reject port 70000");
    assert!(
        !run_dir.join("web.pid").exists(),
        "clap rejection must leave no pidfile"
    );
}

/// Missing board dir => typed refusal, nonzero exit, no pidfile, no serve —
/// including the default resolution (no runs/ at all).
#[test]
fn web_refuses_missing_board_dir() {
    let tmp = TempDir::new("noboard");
    fs::create_dir_all(tmp.path().join("runs")).expect("runs root");

    let sink = OutSink::new(tmp.path(), "missing");
    let stdout_f = fs::File::create(&sink.0).expect("stdout sink");
    let stderr_f = stdout_f.try_clone().expect("stderr sink");
    let mut cmd = rsi_serve();
    let out = cmd
        .current_dir(tmp.path())
        .args([
            "web",
            "--run-dir",
            tmp.path().join("nope").to_str().unwrap(),
        ])
        .env("REDRSI_WEB_TOKEN", "t-not-used")
        .env("TMPDIR", tmp.lock_dir())
        .stdout(Stdio::from(stdout_f))
        .stderr(Stdio::from(stderr_f))
        .output()
        .expect("spawn web --run-dir missing");
    assert_ne!(
        out.status.code(),
        Some(0),
        "missing board dir must exit nonzero"
    );
    let stderr = sink.text();
    assert!(
        stderr.contains("does not exist"),
        "refusal must name the missing dir: {stderr}"
    );
    drop(sink);

    // Default resolution with an empty runs/ tree => the board-locator bail.
    let mut cmd = rsi_serve();
    let out = cmd
        .current_dir(tmp.path())
        .arg("web")
        .env("REDRSI_WEB_TOKEN", "t-not-used")
        .env("TMPDIR", tmp.lock_dir())
        .output()
        .expect("spawn web default");
    assert_ne!(out.status.code(), Some(0), "empty runs/ must exit nonzero");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("shared_board.json"),
        "locator refusal must name the board: {stderr}"
    );
}

/// The full serve loop: golden board served value-identical behind the
/// bearer, page + healthz gates, startup line hygiene (URL + source, never
/// the token), `web.pid` identity, SIGTERM → exit 0 + pidfile removed, and
/// a second launch refused while the first lives (one observatory per run
/// dir).
#[test]
fn web_serves_board_page_and_shuts_down_cleanly() {
    let tmp = TempDir::new("serve");
    let run_dir = fixture_run_dir(&tmp, "r1");
    let port = free_port();
    let token = "e2e-bearer-token-c4d9";

    let sink = OutSink::new(tmp.path(), "serve");
    let mut child = spawn_web(&tmp, &run_dir, port, Some(token), &sink);
    let pid = child.id();

    // Readiness: /healthz needs no auth (T1).
    wait_until(Duration::from_secs(15), "healthz", || probe_healthz(port));

    // Startup line: loopback URL + token source; the token value itself
    // must never appear (log-hygiene contract).
    let text = sink.text();
    assert!(
        text.contains(&format!("http://127.0.0.1:{port}")),
        "startup must print the loopback URL: {text}"
    );
    assert!(
        text.contains("token"),
        "startup must report token status: {text}"
    );
    assert!(!text.contains(token), "startup must never echo the token");

    // /api/board: 200 + value-identity vs the COPIED golden fixture.
    let (status, head, body) = http_get(port, "/api/board", Some(token));
    assert_eq!(status, 200, "board must serve with the bearer: {head}");
    assert!(
        head.to_ascii_lowercase().contains("application/json"),
        "board content-type: {head}"
    );
    let fixture = fs::read(run_dir.join("shared_board.json")).expect("read copied fixture");
    let served: Value = serde_json::from_slice(&body).expect("board JSON parses");
    let expected: Value = serde_json::from_slice(&fixture).expect("fixture JSON parses");
    assert_eq!(served, expected, "served board must be value-identical");

    // `/api/status` alias (the template's verbatim fetch URL, T3).
    assert_eq!(http_get(port, "/api/status", Some(token)).0, 200);

    // `/`: the vendored observatory page, 200 text/html.
    let (status, head, body) = http_get(port, "/", Some(token));
    assert_eq!(status, 200, "page must serve with the bearer: {head}");
    assert!(
        head.to_ascii_lowercase().contains("text/html"),
        "page content-type: {head}"
    );
    assert!(!body.is_empty(), "page body must not be empty");

    // Auth gates: no token / wrong token => 401 on both protected routes.
    assert_eq!(http_get(port, "/api/board", None).0, 401);
    assert_eq!(http_get(port, "/", None).0, 401);
    assert_eq!(http_get(port, "/api/board", Some("wrong-token")).0, 401);

    // web.pid: our pid, daemon.pid format ("<pid>\n").
    let pid_text = fs::read_to_string(run_dir.join("web.pid")).expect("web.pid");
    assert_eq!(
        pid_text.trim(),
        pid.to_string(),
        "web.pid must carry the server pid"
    );

    // Double-serve refusal: a second `web` on another port against the
    // same run dir fails closed while the first lives.
    let sink2 = OutSink::new(tmp.path(), "double");
    let port2 = free_port();
    let mut second = spawn_web(&tmp, &run_dir, port2, Some(token), &sink2);
    let second_status = second.wait().expect("wait double-serve");
    assert_ne!(
        second_status.code(),
        Some(0),
        "double-serve must be refused while web.pid is live"
    );
    let second_err = sink2.text();
    assert!(
        second_err.contains("already running"),
        "double-serve refusal must say so: {second_err}"
    );
    // The first server survived the refusal attempt.
    assert_eq!(http_get(port, "/healthz", None).0, 200);

    // SIGTERM => clean exit 0 + pidfile self-removal.
    assert_eq!(unsafe { kill(pid as i32, SIGTERM) }, 0, "SIGTERM delivery");
    let status = wait_until_status(Duration::from_secs(15), &mut child);
    assert_eq!(status.code(), Some(0), "SIGTERM must exit 0 cleanly");
    assert!(
        !run_dir.join("web.pid").exists(),
        "clean shutdown must remove web.pid"
    );
    assert!(!pid_alive(pid), "process must be gone");
}

fn wait_until_status(timeout: Duration, child: &mut Child) -> std::process::ExitStatus {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            return status;
        }
        if Instant::now() >= deadline {
            panic!("timed out after {timeout:?} waiting for web exit");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// `stop` reaps the observatory: same identity-verified web.pid leg as the
/// daemon (mod.rs stop / upstream run.py:471) — SIGTERM delivered, process
/// exits, pidfile cleaned, stop exits 0.
#[test]
fn stop_reaps_web_pid() {
    let tmp = TempDir::new("stopreap");
    let run_dir = fixture_run_dir(&tmp, "r1");
    let port = free_port();
    let token = "stop-reap-token-b2e7";

    let sink = OutSink::new(tmp.path(), "stopreap");
    let mut child = spawn_web(&tmp, &run_dir, port, Some(token), &sink);
    let pid = child.id();
    wait_until(Duration::from_secs(15), "healthz before stop", || {
        probe_healthz(port)
    });
    assert_eq!(
        fs::read_to_string(run_dir.join("web.pid")).unwrap().trim(),
        pid.to_string()
    );

    let mut stop_cmd = rsi_serve();
    let out = stop_cmd
        .current_dir(tmp.path())
        .args(["stop", "--run-dir", run_dir.to_str().unwrap()])
        .env("TMPDIR", tmp.lock_dir())
        .output()
        .expect("spawn rsi-serve stop");
    assert!(
        out.status.success(),
        "stop must exit 0: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(&format!(
            "Sent SIGTERM to rsi-serve web observatory PID {pid}"
        )),
        "stop must signal the web.pid process with the upstream label: {stdout}"
    );

    let status = wait_until_status(Duration::from_secs(15), &mut child);
    assert_eq!(status.code(), Some(0), "SIGTERM'd web must exit 0");
    assert!(
        !run_dir.join("web.pid").exists(),
        "stop must clean the web pidfile once it exits"
    );
    assert!(!pid_alive(pid), "process must be gone");
    // The port is free again (listener closed on graceful shutdown).
    assert!(
        TcpStream::connect(("127.0.0.1", port)).is_err(),
        "port must be released after stop"
    );
}

/// M3 adv-review M-2: a hostile shared run dir plants `web.pid` as a
/// symlink. The write leg must refuse (typed, exit 1) instead of following
/// the link — the pre-fix `fs::write` truncated/created the link target
/// (arbitrary-file write primitive), and the read leg silently treated an
/// unreadable link as "absent" and sailed on to the write. Both plant
/// shapes are checked: dangling (target must NOT be created) and a link to
/// a dead-pid file (must NOT be treated as stale-and-unlinked). The victim
/// stays byte-intact and the link itself is left in place.
#[test]
fn web_refuses_symlinked_pidfile_and_victim_intact() {
    for (tag, seed) in [("dangling", None), ("deadnum", Some("4294967290\n"))] {
        let tmp = TempDir::new(&format!("symlinkpid-{tag}"));
        let run_dir = fixture_run_dir(&tmp, "r1");
        let victim = tmp.path().join("victim.txt");
        if let Some(body) = seed {
            fs::write(&victim, body).expect("seed victim");
        }
        let link = run_dir.join("web.pid");
        std::os::unix::fs::symlink(&victim, &link).expect("symlink");

        let sink = OutSink::new(tmp.path(), tag);
        let mut child = spawn_web(
            &tmp,
            &run_dir,
            free_port(),
            Some("symlink-probe-token"),
            &sink,
        );
        // Bounded wait: a refusal exits fast; the pre-fix behavior (write
        // through the link, then serve forever) never exits — kill and
        // fail loudly instead of hanging the suite.
        let status = {
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                if let Ok(Some(s)) = child.try_wait() {
                    break s;
                }
                if Instant::now() >= deadline {
                    let _ = unsafe { kill(child.id() as i32, SIGTERM) };
                    let _ = child.wait();
                    panic!("web must refuse the symlinked pidfile, not serve through it");
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        };
        assert_ne!(
            status.code(),
            Some(0),
            "symlinked pidfile must be a typed refusal (exit 1)"
        );
        let stderr = sink.text();
        assert!(
            stderr.contains("symlink"),
            "refusal must say why, got: {stderr}"
        );
        assert!(link.is_symlink(), "the planted link must stay untouched");
        match seed {
            None => assert!(
                !victim.exists(),
                "dangling target must NOT be created through the link"
            ),
            Some(body) => assert_eq!(
                fs::read_to_string(&victim).expect("victim intact"),
                body,
                "victim must stay byte-intact"
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// M4 bootwire — observatory collector config passthroughs (--runs-root /
// --clusters-json). Additive flags: default behavior (no flags) must be
// byte-unchanged, token rules untouched, 401 bodies untouched.
// ---------------------------------------------------------------------------

/// Spawn `web` with extra raw args appended after the standard set.
fn spawn_web_extra(
    tmp: &TempDir,
    run_dir: &Path,
    port: u16,
    token: Option<&str>,
    sink: &OutSink,
    extra: &[&str],
) -> Child {
    let out = fs::File::create(&sink.0).expect("open stdout sink");
    let err = out.try_clone().expect("clone stderr sink");
    let mut cmd = rsi_serve();
    cmd.current_dir(tmp.path())
        .args([
            "web",
            "--port",
            &port.to_string(),
            "--run-dir",
            run_dir.to_str().expect("utf8 run dir"),
        ])
        .args(extra)
        .env("TMPDIR", tmp.lock_dir())
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err));
    if let Some(token) = token {
        cmd.env("REDRSI_WEB_TOKEN", token);
    }
    cmd.spawn().expect("spawn rsi-serve web")
}

/// Wait for a child to exit within a bounded window (a refusal exits fast);
/// kill + fail loudly otherwise so the suite never hangs.
fn wait_exit_bounded(child: &mut Child, what: &str) -> std::process::ExitStatus {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(Some(s)) = child.try_wait() {
            return s;
        }
        if Instant::now() >= deadline {
            let _ = unsafe { kill(child.id() as i32, SIGTERM) };
            let _ = child.wait();
            panic!("web must exit ({what}), not serve");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// `--runs-root` makes the collector scan sibling run dirs: with two runs
/// under the root, `/api/status` serves BOTH clusters; with the flag absent
/// the snapshot carries only the configured board (byte-unchanged default).
#[test]
fn web_runs_root_flag_scans_sibling_runs() {
    let tmp = TempDir::new("runsroot");
    let runs_root = tmp.path().join("runs");
    fs::create_dir_all(&runs_root).expect("runs root");
    let run_a = fixture_run_dir(&tmp, "a");
    let run_b = fixture_run_dir(&tmp, "b");
    assert!(
        run_b.join("shared_board.json").is_file(),
        "sibling fixture seeded"
    );

    // (a) default (no --runs-root): configured board only.
    let port_default = free_port();
    let sink_default = OutSink::new(tmp.path(), "default");
    let mut child_default = spawn_web(
        &tmp,
        &run_a,
        port_default,
        Some("tok-runsroot"),
        &sink_default,
    );
    wait_until(Duration::from_secs(10), "default healthz", || {
        probe_healthz(port_default)
    });
    let (status, _, body) = http_get(port_default, "/api/status", Some("tok-runsroot"));
    assert_eq!(status, 200, "default /api/status must serve");
    let v: Value = serde_json::from_slice(&body).expect("snapshot json");
    let clusters = v["clusters"].as_array().cloned().unwrap_or_default();
    assert_eq!(
        clusters.len(),
        1,
        "no --runs-root => exactly the configured board (byte-unchanged), got {clusters:?}"
    );
    let _ = unsafe { kill(child_default.id() as i32, SIGTERM) };
    let _ = child_default.wait();

    // (b) --runs-root: sibling run dirs join the snapshot.
    let port_flag = free_port();
    let sink_flag = OutSink::new(tmp.path(), "flag");
    let mut child_flag = spawn_web_extra(
        &tmp,
        &run_a,
        port_flag,
        Some("tok-runsroot"),
        &sink_flag,
        &["--runs-root", runs_root.to_str().expect("utf8 root")],
    );
    wait_until(Duration::from_secs(10), "runs-root healthz", || {
        probe_healthz(port_flag)
    });
    let (status, _, body) = http_get(port_flag, "/api/status", Some("tok-runsroot"));
    assert_eq!(status, 200, "--runs-root /api/status must serve");
    let v: Value = serde_json::from_slice(&body).expect("snapshot json");
    let clusters = v["clusters"].as_array().cloned().unwrap_or_default();
    assert_eq!(
        clusters.len(),
        2,
        "--runs-root must add the sibling run (configured + sibling), got {clusters:?}"
    );
    let dirs: Vec<&str> = clusters
        .iter()
        .filter_map(|c| c["run_dir"].as_str())
        .collect();
    assert!(
        dirs.iter().any(|d| d.contains("/a")) && dirs.iter().any(|d| d.contains("/b")),
        "both run dirs must appear, got {dirs:?}"
    );
    let _ = unsafe { kill(child_flag.id() as i32, SIGTERM) };
    let _ = child_flag.wait();
}

/// `--clusters-json` is a validated passthrough: a valid array serves
/// (inert until the T5 prober — the local snapshot is unaffected), a
/// malformed/non-array document is a typed fail-closed refusal with NO
/// pidfile and NO serve.
#[test]
fn web_clusters_json_flag_validates_and_passes_through() {
    let tmp = TempDir::new("clustersjson");
    let run_dir = fixture_run_dir(&tmp, "r1");

    // (a) valid array => serves; local snapshot unchanged (NoRemoteLeg).
    let good = tmp.path().join("clusters.json");
    fs::write(
        &good,
        r#"[{"id":"remote-1","ip":"10.0.0.9","card":"8xH800","engine":"sglang","model":"m","run_dir":"/r"}]"#,
    )
    .expect("seed clusters");
    let port_good = free_port();
    let sink_good = OutSink::new(tmp.path(), "good");
    let mut child_good = spawn_web_extra(
        &tmp,
        &run_dir,
        port_good,
        Some("tok-clusters"),
        &sink_good,
        &["--clusters-json", good.to_str().expect("utf8")],
    );
    wait_until(Duration::from_secs(10), "clusters healthz", || {
        probe_healthz(port_good)
    });
    let (status, _, body) = http_get(port_good, "/api/status", Some("tok-clusters"));
    assert_eq!(status, 200, "valid --clusters-json must serve");
    let v: Value = serde_json::from_slice(&body).expect("snapshot json");
    let clusters = v["clusters"].as_array().cloned().unwrap_or_default();
    assert_eq!(
        clusters.len(),
        1,
        "remote inventory is inert without a probing leg (NoRemoteLeg), got {clusters:?}"
    );
    // 401 body unchanged by the new flags (token rules untouched) —
    // checked while the server is still up.
    let (status401, _, body401) = http_get(port_good, "/api/status", None);
    assert_eq!(status401, 401);
    assert_eq!(&body401[..], b"{\"error\":\"unauthorized\"}");
    let _ = unsafe { kill(child_good.id() as i32, SIGTERM) };
    let _ = child_good.wait();

    // (b) non-array document => typed refusal, nonzero exit, NO pidfile.
    let bad = tmp.path().join("clusters-bad.json");
    fs::write(&bad, r#"{"id":"not-an-array"}"#).expect("seed bad clusters");
    let port_bad = free_port();
    let sink_bad = OutSink::new(tmp.path(), "bad");
    let mut child_bad = spawn_web_extra(
        &tmp,
        &run_dir,
        port_bad,
        Some("tok-clusters"),
        &sink_bad,
        &["--clusters-json", bad.to_str().expect("utf8")],
    );
    let status = wait_exit_bounded(&mut child_bad, "non-array clusters-json refusal");
    assert_ne!(
        status.code(),
        Some(0),
        "non-array clusters-json must refuse"
    );
    let stderr = sink_bad.text();
    assert!(
        stderr.contains("clusters-json") && stderr.contains("array"),
        "refusal must name the flag + shape, got: {stderr}"
    );
    assert!(
        !run_dir.join("web.pid").exists(),
        "a refused passthrough must leave no pidfile"
    );
}
