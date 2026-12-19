//! M4 group C (T5) — real [`SshTransport`] behind [`HookPeerTransport`]:
//! argv-shape, strict-host-key, injection-safety, and error-sanitization
//! tests. **No test here ever spawns `ssh`**: every leg runs through a
//! recording [`SshLegBackend`] fake or pure builders; the live-exercise test
//! is env-gated (`RSI_SSH_LIVE=1`, pod-gated — see the task report).
//!
//! Upstream shapes pinned here (read-only references):
//! - `workspace.py:81-93` `_ssh_base_args_for` (ControlMaster/ControlPath/
//!   ControlPersist, `root@host`, `-p` port) — hardened here:
//!   `StrictHostKeyChecking=yes` and NO `UserKnownHostsFile=/dev/null`
//!   (upstream's pair disables host-key verification; the M4 brief forbids
//!   any disable flag). BatchMode=yes is upstream-faithful.
//! - `workspace.py:115-140` `_sync_rel_paths_to_host`: `tar -cf -` piped
//!   into remote `mkdir -p <q> && tar -xf - -C <q>`, 90s ssh budget.
//! - `workspace.py:98-110` `_run_peer_ssh`: proxy-env strip, timeout.
//! - `hotswap.py:134-137`: `cat <q(status)> 2>/dev/null; rm -f <q(cmd)>
//!   <q(status)>` with a 10s budget.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rsi_runtime::hook_channel::{
    ChildSpawner, HookPeerTransport, RealSshBackend, SshLegBackend, SshTransport,
    SshTransportConfig, peer_fetch_remove_cmd, peer_stage_remote_cmd, ssh_base_argv, ssh_clean_env,
    validate_ssh_host,
};

// ---------------------------------------------------------------------------
// Temp dirs (same pattern as tests/hook_channel.rs — no tempfile crate)
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        p.push(format!("rsi-ssh-{}-{}-{}", tag, std::process::id(), {
            use std::sync::atomic::{AtomicU32, Ordering};
            static N: AtomicU32 = AtomicU32::new(0);
            N.fetch_add(1, Ordering::Relaxed)
        }));
        std::fs::create_dir_all(&p).expect("temp dir");
        Self(p)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Recording backend — the only "transport" the hermetic tests see
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum LegCall {
    Stage {
        host: String,
        remote_dir: String,
        file_name: String,
        timeout: Duration,
    },
    Run {
        host: String,
        remote_cmd: String,
        timeout: Duration,
    },
}

#[derive(Default)]
struct RecordingBackend {
    calls: Mutex<Vec<LegCall>>,
    stage_result: Mutex<Option<String>>,
    run_result: Mutex<Option<Result<Vec<u8>, String>>>,
}

impl RecordingBackend {
    fn calls(&self) -> Vec<LegCall> {
        self.calls.lock().expect("rec poisoned").clone()
    }
}

impl SshLegBackend for RecordingBackend {
    fn stage_tar(
        &self,
        host: &str,
        remote_dir: &str,
        _local_dir: &Path,
        file_name: &str,
        timeout: Duration,
    ) -> Result<(), rsi_runtime::hook_channel::HookError> {
        self.calls
            .lock()
            .expect("rec poisoned")
            .push(LegCall::Stage {
                host: host.to_owned(),
                remote_dir: remote_dir.to_owned(),
                file_name: file_name.to_owned(),
                timeout,
            });
        match self.stage_result.lock().expect("rec poisoned").clone() {
            Some(msg) => Err(rsi_runtime::hook_channel::HookError::new(msg)),
            None => Ok(()),
        }
    }

    fn run_remote(
        &self,
        host: &str,
        remote_cmd: &str,
        timeout: Duration,
    ) -> Result<Vec<u8>, rsi_runtime::hook_channel::HookError> {
        self.calls.lock().expect("rec poisoned").push(LegCall::Run {
            host: host.to_owned(),
            remote_cmd: remote_cmd.to_owned(),
            timeout,
        });
        match self.run_result.lock().expect("rec poisoned").clone() {
            Some(Ok(bytes)) => Ok(bytes),
            Some(Err(msg)) => Err(rsi_runtime::hook_channel::HookError::new(msg)),
            None => Ok(Vec::new()),
        }
    }
}

fn transport(backend: Arc<RecordingBackend>) -> SshTransport {
    SshTransport::with_backend(SshTransportConfig::default(), backend)
}

// ---------------------------------------------------------------------------
// 1. argv shape — upstream-faithful except the hardened host-key policy
// ---------------------------------------------------------------------------

#[test]
fn ssh_base_argv_matches_upstream_shape_with_strict_hostkey() {
    // Upstream-faithful EXCEPT the ControlPath: M3 moved it off the
    // predictable world-writable `/tmp` path into the per-controller
    // 0700 dir with a random nonce suffix. Nonce pinned here so the
    // whole vector stays byte-exact.
    let cfg = SshTransportConfig {
        control_dir: PathBuf::from("/run/user/1000/orsi-ssh-ctl-test"),
        ctl_nonce: "0123abcd4567ef01".to_owned(),
        ..Default::default()
    };
    let argv = ssh_base_argv(&cfg, "decode-host-1");
    assert_eq!(
        argv,
        vec![
            "ssh",
            "-p",
            "2345", // upstream run.py:633 default
            "-o",
            "BatchMode=yes", // non-interactive (workspace.py:86)
            "-o",
            "StrictHostKeyChecking=yes", // HARDENED: upstream is `no`
            "-o",
            "ControlMaster=auto",
            "-o",
            "ControlPath=/run/user/1000/orsi-ssh-ctl-test/orsi-peer-decode-host-1-2345-0123abcd4567ef01.sock",
            "-o",
            "ControlPersist=600",
            "root@decode-host-1",
        ]
    );
}

#[test]
fn ssh_base_argv_never_carries_a_hostkey_disable_flag() {
    for host in ["decode-host-1", "10.0.0.5", "peer_a.example.com"] {
        let argv = ssh_base_argv(&SshTransportConfig::default(), host);
        let joined = argv.join(" ");
        assert!(
            !joined.contains("StrictHostKeyChecking=no"),
            "host-key verification must never be disabled"
        );
        assert!(
            !joined.contains("UserKnownHostsFile"),
            "known_hosts must never be redirected (upstream's /dev/null pair is the disable flag)"
        );
        assert!(joined.contains("BatchMode=yes"));
    }
}

#[test]
fn ssh_base_argv_respects_configured_port_and_control_dir() {
    let cfg = SshTransportConfig {
        port: 2222,
        control_dir: PathBuf::from("/run/orsi/ctl"),
        ctl_nonce: "a1b2c3d4e5f60718".to_owned(),
        ..Default::default()
    };
    let argv = ssh_base_argv(&cfg, "p1");
    assert!(argv.contains(&"2222".to_owned()));
    assert!(
        argv.contains(
            &"ControlPath=/run/orsi/ctl/orsi-peer-p1-2222-a1b2c3d4e5f60718.sock".to_owned()
        )
    );
}

#[test]
fn default_config_pins_upstream_timeouts_and_port() {
    let cfg = SshTransportConfig::default();
    assert_eq!(cfg.port, 2345);
    assert_eq!(cfg.stage_timeout, Duration::from_secs(90)); // workspace.py:137
    assert_eq!(cfg.fetch_timeout, Duration::from_secs(10)); // hotswap.py:137
    // M3: control_dir is NO LONGER upstream's world-writable /tmp
    // (workspace.py:82 parity deliberately broken — a predictable
    // ControlPath there is plantable); it is a per-controller private
    // dir carrying the random nonce.
    assert_ne!(cfg.control_dir, PathBuf::from("/tmp"));
    assert!(cfg.control_dir.to_string_lossy().contains(&cfg.ctl_nonce));
    // The nonce is 8 random bytes, hex — unpredictable per controller.
    assert_eq!(cfg.ctl_nonce.len(), 16);
    assert!(cfg.ctl_nonce.chars().all(|c| c.is_ascii_hexdigit()));
    let other = SshTransportConfig::default();
    assert_ne!(cfg.control_dir, other.control_dir, "per-controller");
    assert_ne!(cfg.ctl_nonce, other.ctl_nonce, "per-controller");
}

// ---------------------------------------------------------------------------
// 2. remote command construction — shlex-quoted, one argv word per path
// ---------------------------------------------------------------------------

#[test]
fn stage_remote_cmd_matches_upstream_mkdir_and_untar() {
    assert_eq!(
        peer_stage_remote_cmd("/srv/run dir"),
        "mkdir -p '/srv/run dir' && tar -xf - -C '/srv/run dir'"
    );
    // Safe path chars ride unquoted (shlex_quote safe-set, deliverable.rs).
    assert_eq!(
        peer_stage_remote_cmd("/runs/latest"),
        "mkdir -p /runs/latest && tar -xf - -C /runs/latest"
    );
}

#[test]
fn fetch_remove_cmd_matches_upstream_cat_and_rm() {
    // hotswap.py:134-137 — `cat <status> 2>/dev/null; rm -f <cmd> <status>`.
    assert_eq!(
        peer_fetch_remove_cmd(
            Path::new("/runs/latest/hook_status_42.json"),
            Path::new("/runs/latest/orsi_cmd_42.json"),
        ),
        "cat /runs/latest/hook_status_42.json 2>/dev/null; rm -f /runs/latest/orsi_cmd_42.json /runs/latest/hook_status_42.json"
    );
}

#[test]
fn hostile_paths_are_single_quoted_not_interpolated() {
    // Hostile basenames (the decode run_dir is attacker-plantable in a
    // hostile-cluster threat model): every metacharacter must end up inside
    // single quotes so the REMOTE shell sees literal words. The command
    // template's own `2>/dev/null;` is deliberately unquoted shell syntax —
    // only the PATH arguments may carry hostile text, and they must be
    // quoted spans.
    let evil = "/runs/latest/hook_st;touch /tmp/pwned $(id) `id` | x & \"q\".json";
    let cmd = peer_fetch_remove_cmd(Path::new(evil), Path::new("/runs/latest/c.json"));
    // Byte-exact shape: evil path single-quoted (it carries shell
    // metacharacters), safe path unquoted (shlex_quote safe-set).
    assert_eq!(
        cmd,
        format!("cat '{evil}' 2>/dev/null; rm -f /runs/latest/c.json '{evil}'")
    );
    // Exactly two quoted spans (the two path args), balanced, and every
    // hostile metacharacter sits INSIDE one of them.
    assert_eq!(cmd.matches('\'').count(), 4, "unbalanced quoting: {cmd}");
    let quoted: Vec<&str> = cmd
        .split('\'')
        .enumerate()
        .filter(|(i, _)| i % 2 == 1)
        .map(|(_, s)| s)
        .collect();
    assert_eq!(quoted.len(), 2);
    for span in &quoted {
        for meta in [';', '$', '`', '|', '&', '(', ')', '<', '>'] {
            if evil.contains(meta) {
                assert!(
                    span.contains(meta),
                    "metacharacter {meta:?} escaped its quoted span"
                );
            }
        }
    }
    // The stage command quotes the remote dir the same way.
    let stage = peer_stage_remote_cmd("/runs/latest;rm -rf /");
    assert_eq!(
        stage,
        "mkdir -p '/runs/latest;rm -rf /' && tar -xf - -C '/runs/latest;rm -rf /'"
    );
}

// ---------------------------------------------------------------------------
// 3. host validation — injection-safe, sanitized (host never echoed)
// ---------------------------------------------------------------------------

#[test]
fn valid_hosts_accepted() {
    for host in [
        "decode-host-1",
        "10.0.0.5",
        "peer_a.example.com",
        "a-b.c_d.e",
        "localhost",
    ] {
        assert!(validate_ssh_host(host).is_ok(), "{host} must be valid");
    }
}

#[test]
fn hostile_hosts_rejected_without_echo() {
    let hostile = [
        "",
        "-oProxyCommand=***", // ssh option injection
        "-x",
        "foo; rm -rf /",
        "foo$(id)",
        "foo`id`",
        "foo|bar",
        "foo\nbar",
        "foo bar",
        "a/b", // ControlPath traversal
        "../etc",
        "root@evil", // destination is constructed as root@host
        "host@",
        &"x".repeat(254),
        "trailing.",
        "-leading",
        "héllo", // non-ASCII
    ];
    for host in hostile {
        let err = validate_ssh_host(host).expect_err("hostile host must be rejected");
        assert_eq!(err.message, "hook peer host rejected");
        // Sanitization: the hostile input never appears in the message
        // (full-input check — a 3-char prefix can false-positive against
        // the word "host" in the fixed vocabulary).
        if !host.is_empty() {
            assert!(!err.message.contains(host), "message leaks input");
        }
    }
}

// ---------------------------------------------------------------------------
// 4. SshTransport legs through the recording backend — no ssh spawned
// ---------------------------------------------------------------------------

#[test]
fn stage_file_pushes_basename_under_same_dir_on_peer() {
    let dir = TempDir::new("stage");
    let local = dir.path().join("orsi_cmd_7.json");
    std::fs::write(&local, b"{}").expect("seed");
    let backend = Arc::new(RecordingBackend::default());
    let t = transport(backend.clone());

    t.stage_file("decode-host-1", &local).expect("stage ok");
    assert_eq!(
        backend.calls(),
        vec![LegCall::Stage {
            host: "decode-host-1".to_owned(),
            remote_dir: dir.path().to_string_lossy().into_owned(),
            file_name: "orsi_cmd_7.json".to_owned(),
            timeout: Duration::from_secs(90),
        }]
    );
}

#[test]
fn stage_file_missing_local_is_typed_and_never_reaches_the_backend() {
    let backend = Arc::new(RecordingBackend::default());
    let t = transport(backend.clone());
    let err = t
        .stage_file("decode-host-1", Path::new("/no/such/orsi_cmd_1.json"))
        .expect_err("missing local file");
    assert_eq!(err.message, "hook peer staging failed");
    assert!(backend.calls().is_empty());
}

#[test]
fn stage_file_hostile_peer_never_reaches_the_backend() {
    let dir = TempDir::new("stage-hostile");
    let local = dir.path().join("orsi_cmd_7.json");
    std::fs::write(&local, b"{}").expect("seed");
    let backend = Arc::new(RecordingBackend::default());
    let t = transport(backend.clone());
    let err = t
        .stage_file("-oProxyCommand=***", &local)
        .expect_err("hostile peer");
    assert_eq!(err.message, "hook peer host rejected");
    assert!(backend.calls().is_empty());
}

#[test]
fn stage_backend_failure_is_typed_and_sanitized() {
    let dir = TempDir::new("stage-fail");
    let local = dir.path().join("orsi_cmd_7.json");
    std::fs::write(&local, b"{}").expect("seed");
    let backend = Arc::new(RecordingBackend::default());
    *backend.stage_result.lock().unwrap() =
        Some("Permission denied (publickey), key ***".to_owned());
    let t = transport(backend);
    let err = t
        .stage_file("decode-host-1", &local)
        .expect_err("backend failure");
    // The backend's raw text (which could carry environment details) must
    // NOT ride through: fixed sanitized vocabulary only.
    assert_eq!(err.message, "hook peer staging failed");
}

#[test]
fn fetch_remove_builds_one_remote_command_and_returns_stdout() {
    let backend = Arc::new(RecordingBackend::default());
    *backend.run_result.lock().unwrap() = Some(Ok(b"{\"ok\": true}".to_vec()));
    let t = transport(backend.clone());
    let out = t
        .fetch_remove(
            "decode-host-1",
            Path::new("/runs/latest/hook_status_9.json"),
            Path::new("/runs/latest/orsi_cmd_9.json"),
        )
        .expect("fetch ok");
    assert_eq!(out, b"{\"ok\": true}");
    assert_eq!(
        backend.calls(),
        vec![LegCall::Run {
            host: "decode-host-1".to_owned(),
            remote_cmd: "cat /runs/latest/hook_status_9.json 2>/dev/null; rm -f /runs/latest/orsi_cmd_9.json /runs/latest/hook_status_9.json".to_owned(),
            timeout: Duration::from_secs(10),
        }]
    );
}

#[test]
fn fetch_remove_empty_stdout_is_ok_not_an_error() {
    // `cat <missing> 2>/dev/null` → EMPTY stdout, exit 0 (rm -f wins the
    // compound status): the engine-never-wrote-status case is a valid
    // empty reply, not a transport error (hotswap.py:138 then folds {}).
    let backend = Arc::new(RecordingBackend::default());
    let t = transport(backend);
    let out = t
        .fetch_remove(
            "decode-host-1",
            Path::new("/r/hook_status_1.json"),
            Path::new("/r/orsi_cmd_1.json"),
        )
        .expect("empty status is ok");
    assert!(out.is_empty());
}

#[test]
fn fetch_remove_backend_failure_is_typed_and_sanitized() {
    let backend = Arc::new(RecordingBackend::default());
    *backend.run_result.lock().unwrap() = Some(Err(
        "ssh: connect to host 10.0.0.5 port 2345: Connection refused".to_owned(),
    ));
    let t = transport(backend);
    let err = t
        .fetch_remove(
            "decode-host-1",
            Path::new("/r/hook_status_1.json"),
            Path::new("/r/orsi_cmd_1.json"),
        )
        .expect_err("backend failure");
    assert_eq!(err.message, "hook peer transport failed");
    assert!(!err.message.contains("10.0.0.5"));
}

#[test]
fn fetch_remove_hostile_peer_never_reaches_the_backend() {
    let backend = Arc::new(RecordingBackend::default());
    let t = transport(backend.clone());
    let err = t
        .fetch_remove(
            "foo; rm -rf /",
            Path::new("/r/s.json"),
            Path::new("/r/c.json"),
        )
        .expect_err("hostile peer");
    assert_eq!(err.message, "hook peer host rejected");
    assert!(backend.calls().is_empty());
}

// ---------------------------------------------------------------------------
// 5. real backend surface — construction + env fence (no spawn)
// ---------------------------------------------------------------------------

#[test]
fn real_backend_constructs_and_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<RealSshBackend>();
    // Default transport wires the real backend; hostile peers still fail
    // BEFORE any spawn (validation precedes the backend call).
    let t = SshTransport::new(SshTransportConfig::default());
    let err = t
        .stage_file("bad host", Path::new("/r/x.json"))
        .expect_err("validation first");
    assert_eq!(err.message, "hook peer host rejected");
}

#[test]
fn clean_env_strips_every_proxy_variable() {
    // workspace.py:99-102 — the six proxy keys never ride the ssh env
    // (a hostile proxy env must not redirect peer traffic).
    let env = ssh_clean_env();
    for key in [
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    ] {
        assert!(!env.iter().any(|(k, _)| k == key), "{key} must be stripped");
    }
}

// ---------------------------------------------------------------------------
// 6. live exercise — POD-GATED (env gate; never runs in CI/hermetic suites)
// ---------------------------------------------------------------------------

#[test]
fn ssh_transport_live_exercise_is_env_gated() {
    // Real ControlMaster legs against a real peer — only on a multi-host
    // pod with RSI_SSH_LIVE=1 and a reachable, known-hosts-trusted peer
    // (RSI_SSH_LIVE_HOST). Strict host-key verification means the peer MUST
    // already be in known_hosts: no disable flag exists to paper over that.
    if std::env::var("RSI_SSH_LIVE").ok().as_deref() != Some("1") {
        eprintln!(
            "skipped: pod-gated live SSH exercise (set RSI_SSH_LIVE=1 + RSI_SSH_LIVE_HOST on a multi-host pod)"
        );
        return;
    }
    let host =
        std::env::var("RSI_SSH_LIVE_HOST").expect("RSI_SSH_LIVE_HOST set with RSI_SSH_LIVE=1");
    let dir = TempDir::new("live");
    let local = dir.path().join("orsi_cmd_live.json");
    std::fs::write(&local, br#"{"live":true}"#).expect("seed");
    let t = SshTransport::new(SshTransportConfig::default());
    t.stage_file(&host, &local).expect("live stage");
    // The staged basename must be readable back through the same transport
    // (cat; rm -f) — and the files must be GONE afterwards.
    let out = t
        .fetch_remove(&host, &dir.path().join("hook_status_live.json"), &local)
        .expect("live fetch");
    assert!(
        out.is_empty(),
        "status was never written; stdout must be empty"
    );
    assert!(!local.exists(), "rm -f leg must remove the staged cmd file");
}

// ---------------------------------------------------------------------------
// 7. M3 — ControlPath planting: the default path must NOT be the fully
// predictable world-writable /tmp path (a local actor planting a rogue
// socket there is trusted by ControlMaster=auto WITHOUT host-key
// verification → decode-peer impersonation).
// ---------------------------------------------------------------------------

#[test]
fn default_control_dir_is_never_the_plantable_tmp_root() {
    // M3 hostile regression: the pre-fix default was `control_dir: /tmp`
    // → `ControlPath=/tmp/orsi-peer-{host}-{port}.sock`, predictable from
    // config and inside a world-writable dir (sticky bit keeps the planted
    // file from being unlinked). The default must move to a private,
    // per-controller dir — never the /tmp root itself.
    let cfg = SshTransportConfig::default();
    assert_ne!(
        cfg.control_dir,
        PathBuf::from("/tmp"),
        "default control_dir must not be the world-writable /tmp root"
    );
}

#[test]
fn rogue_socket_at_the_old_predictable_path_is_never_multiplexed() {
    // Integration form (hermetic, no ssh spawned): plant the rogue master
    // at the OLD predictable path, then assert the transport's argv never
    // names it — the client can only ever multiplex onto its own per-
    // controller path, so a planted socket at the old path is never
    // trusted (fails closed: either a fresh verified master or an error).
    let host = "decode-host-1";
    let rogue = PathBuf::from(format!("/tmp/orsi-peer-{host}-2345.sock"));
    std::fs::write(&rogue, b"rogue master").expect("plant rogue socket");

    let cfg = SshTransportConfig::default();
    let argv = ssh_base_argv(&cfg, host);
    let ctl = argv
        .iter()
        .find(|a| a.starts_with("ControlPath="))
        .expect("ControlPath arg")
        .to_owned();
    assert_ne!(
        ctl,
        format!("ControlPath={}", rogue.to_string_lossy()),
        "transport must never target the predictable /tmp path"
    );
    let rogue_s = rogue.to_string_lossy().into_owned();
    assert!(
        !argv.iter().any(|a| a.contains(&rogue_s)),
        "rogue path must not appear anywhere in the argv"
    );
    // The control path must live UNDER the (private, per-controller)
    // control_dir — not directly in a world-writable root.
    let ctl_path = PathBuf::from(ctl.trim_start_matches("ControlPath="));
    assert_eq!(ctl_path.parent(), Some(cfg.control_dir.as_path()));
    // On every real deployment host (XDG_RUNTIME_DIR or HOME set) the dir
    // is private; the no-env last resort is a random 0700 SUBDIR of the
    // temp dir — never the /tmp root itself (asserted above).
    assert_ne!(ctl_path.parent(), Some(Path::new("/tmp")));

    std::fs::remove_file(&rogue).ok();
}

#[test]
fn ensure_control_dir_creates_0700_and_refuses_plantable_dirs() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new("ctl-dir");

    // Missing → created 0700 in ONE step (DirBuilder mode: no 0755
    // window in which a local actor could slip inside).
    let target = dir.path().join("ssh-ctl");
    let cfg = SshTransportConfig {
        control_dir: target.clone(),
        ..Default::default()
    };
    cfg.ensure_control_dir().expect("created 0700");
    let md = std::fs::metadata(&target).expect("metadata");
    assert!(md.is_dir());
    assert_eq!(md.permissions().mode() & 0o777, 0o700);
    // Idempotent (concurrent legs, restarts).
    cfg.ensure_control_dir().expect("idempotent");

    // World-writable dir → typed refusal, fixed sanitized vocabulary
    // (the path is never echoed — a plantable control dir must never
    // pass, whatever its name).
    let ww = dir.path().join("ww");
    std::fs::create_dir(&ww).expect("mk ww");
    std::fs::set_permissions(&ww, std::fs::Permissions::from_mode(0o777)).expect("chmod");
    let cfg_ww = SshTransportConfig {
        control_dir: ww.clone(),
        ..Default::default()
    };
    let err = cfg_ww
        .ensure_control_dir()
        .expect_err("world-writable refused");
    assert_eq!(err.message, "hook peer control dir refused");
    assert!(!err.message.contains("ww"));

    // A FILE at the control path → typed refusal too (a planted regular
    // file is not a control socket host).
    let f = dir.path().join("afile");
    std::fs::write(&f, b"x").expect("mk file");
    let cfg_f = SshTransportConfig {
        control_dir: f,
        ..Default::default()
    };
    assert_eq!(
        cfg_f
            .ensure_control_dir()
            .expect_err("file refused")
            .message,
        "hook peer control dir refused"
    );

    // The DEFAULT config materializes its per-controller dir 0700.
    let dcfg = SshTransportConfig::default();
    dcfg.ensure_control_dir().expect("default control dir");
    let md = std::fs::metadata(&dcfg.control_dir).expect("default md");
    assert_eq!(md.permissions().mode() & 0o777, 0o700);
    std::fs::remove_dir(&dcfg.control_dir).ok(); // clean the test side effect
}

// ---------------------------------------------------------------------------
// 8. M4 group-C LOW/NOTE fixes — scripted SPAWN seam (L1 reap ordering,
//    L2 bounded stdout cap, N4 tar argv fence). Still NO `ssh` is ever
//    spawned: the fake resolves the `ssh` program name to a scripted
//    outcome and hands back harmless local helper children (`sleep`,
//    `head`) in its place; the `tar` leg really spawns (local file
//    archiver, hermetic).
// ---------------------------------------------------------------------------

/// The 1 MiB status cap (`MAX_PEER_STATUS_BYTES`, private) — mirrored here
/// so the boundary tests pin the DECLARED ceiling.
const PEER_STATUS_CAP: usize = 1024 * 1024;

#[derive(Clone, PartialEq)]
enum SshScript {
    /// The spawn fails outright (ssh missing / not executable).
    FailSpawn,
    /// A real local child that never exits on its own (killed at the
    /// deadline): `exec sleep 30` — single pid, no orphan pipe holders.
    Hang,
    /// Writes `n` bytes to stdout, then HANGS (over-cap flood + stall).
    Flood(usize),
    /// Writes `n` bytes to stdout, then exits 0 (boundary tests).
    FloodExit(usize),
    /// Exits non-zero with no output.
    ExitFail,
}

/// One recorded spawn: (program, args) — the argv the production code
/// attempted to launch.
type SpawnRecord = (String, Vec<String>);

#[derive(Clone)]
struct ScriptedSpawner {
    log: Arc<Mutex<Vec<SpawnRecord>>>,
    ssh: Arc<Mutex<SshScript>>,
}

impl ScriptedSpawner {
    fn new(ssh: SshScript) -> Self {
        Self {
            log: Arc::new(Mutex::new(Vec::new())),
            ssh: Arc::new(Mutex::new(ssh)),
        }
    }

    /// Every spawn the production code attempted: (program, args).
    fn spawns(&self) -> Vec<SpawnRecord> {
        self.log.lock().expect("log poisoned").clone()
    }
}

impl ChildSpawner for ScriptedSpawner {
    fn spawn(&self, cmd: &mut Command) -> std::io::Result<Child> {
        let program = cmd.get_program().to_string_lossy().into_owned();
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        self.log
            .lock()
            .expect("log poisoned")
            .push((program.clone(), args));
        if program != "ssh" {
            // The tar leg (and anything else non-ssh): really spawn.
            return cmd.spawn();
        }
        match &*self.ssh.lock().expect("script poisoned") {
            SshScript::FailSpawn => Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "scripted: no ssh",
            )),
            // The helper's stdio mirrors the leg the production code wires
            // (piped stdout/stderr, null stdin): run_remote/stage_tar take
            // the pipes off the RETURNED child, so the helper must own
            // them — inheriting the test binary's stdout would leak the
            // flood bytes into the harness and starve the leg.
            SshScript::Hang => Command::new("sh")
                .arg("-c")
                .arg("exec sleep 30")
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn(),
            SshScript::Flood(n) => Command::new("sh")
                .arg("-c")
                .arg(format!("head -c {n} /dev/zero; exec sleep 30"))
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn(),
            SshScript::FloodExit(n) => Command::new("sh")
                .arg("-c")
                .arg(format!("head -c {n} /dev/zero"))
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn(),
            SshScript::ExitFail => Command::new("sh")
                .arg("-c")
                .arg("exit 3")
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn(),
        }
    }
}

fn backend_cfg(dir: &Path) -> SshTransportConfig {
    SshTransportConfig {
        control_dir: dir.join("ssh-ctl"),
        ..Default::default()
    }
}

fn backend(spawner: ScriptedSpawner, dir: &Path) -> RealSshBackend {
    RealSshBackend::with_spawner(backend_cfg(dir), Arc::new(spawner))
}

/// PIDs of ZOMBIE `tar` children of THIS test process (state `Z`,
/// ppid == self, comm == "tar"). A killed-but-unwaited child lingers
/// here until reaped — L1's exact failure mode (repeated staging
/// failures accumulate zombies until controller exit). The comm filter
/// keeps the count immune to OTHER tests' transient helper children
/// (the suite runs tests in parallel threads); only the stage_tar legs
/// ever spawn `tar`.
fn zombie_tar_pids() -> Vec<i32> {
    let me = std::process::id() as i64;
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return out;
    };
    for e in entries.flatten() {
        let Ok(pid) = e.file_name().to_string_lossy().parse::<i64>() else {
            continue;
        };
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
            continue;
        };
        // comm may carry spaces/parens — state/ppid follow the LAST ')'.
        let Some(close) = stat.rfind(')') else {
            continue;
        };
        let comm = stat
            .split_once('(')
            .and_then(|(_, r)| r.split_once(')'))
            .map(|(c, _)| c)
            .unwrap_or("");
        let mut rest = stat[close + 1..].split_whitespace();
        let state = rest.next().unwrap_or("");
        let ppid = rest
            .next()
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(-1);
        if state == "Z" && ppid == me && comm == "tar" {
            out.push(pid as i32);
        }
    }
    out
}

/// Serializes the two zombie-scanning tests: the /proc scan is
/// process-global, and while the suite runs tests in parallel threads,
/// the OTHER L1 test's transient (synchronously-reaped) tar children
/// could be caught mid-flight. Each test's own children are reaped
/// inside `stage_tar`, so serialized the delta is deterministic.
static L1_ZOMBIE_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn stage_tar_ssh_spawn_failure_reaps_the_tar_child() {
    // L1 hostile regression: pre-fix the spawn-failure path did
    // `let _ = tar.kill();` with NO wait — every failed staging left a
    // zombie until controller exit. Loop the failure (the review's test
    // idea): the zombie count must not grow.
    let _guard = L1_ZOMBIE_LOCK.lock().expect("L1 zombie scan serialized");
    let dir = TempDir::new("l1-spawnfail");
    let local = dir.path().join("orsi_cmd_1.json");
    std::fs::write(&local, b"{}").expect("seed");
    let b = backend(ScriptedSpawner::new(SshScript::FailSpawn), dir.path());

    let before = zombie_tar_pids().len();
    for _ in 0..5 {
        let err = b
            .stage_tar(
                "decode-host-1",
                &dir.path().to_string_lossy(),
                dir.path(),
                "orsi_cmd_1.json",
                Duration::from_secs(5),
            )
            .expect_err("scripted spawn failure");
        assert_eq!(err.message, "hook peer staging failed");
    }
    // tar exits on its own within ms (EPIPE/kill); give it a moment, then
    // the zombie count must be UNCHANGED — every killed child reaped.
    std::thread::sleep(Duration::from_millis(300));
    let after = zombie_tar_pids().len();
    assert_eq!(
        before, after,
        "killed-but-unreaped tar zombies accumulated (L1)"
    );
}

#[test]
fn stage_tar_ssh_timeout_reaps_the_tar_child() {
    // L1 hostile regression, deadline path: pre-fix `tar.kill()` then an
    // immediate Err — the bounded tar wait ran ONLY on the success path.
    // The typed timeout error is preserved.
    let _guard = L1_ZOMBIE_LOCK.lock().expect("L1 zombie scan serialized");
    let dir = TempDir::new("l1-timeout");
    let local = dir.path().join("orsi_cmd_1.json");
    std::fs::write(&local, b"{}").expect("seed");
    let b = backend(ScriptedSpawner::new(SshScript::Hang), dir.path());

    let before = zombie_tar_pids().len();
    for _ in 0..3 {
        let err = b
            .stage_tar(
                "decode-host-1",
                &dir.path().to_string_lossy(),
                dir.path(),
                "orsi_cmd_1.json",
                Duration::from_millis(200),
            )
            .expect_err("scripted ssh hang");
        assert_eq!(err.message, "hook peer staging timed out");
    }
    std::thread::sleep(Duration::from_millis(300));
    let after = zombie_tar_pids().len();
    assert_eq!(
        before, after,
        "killed-but-unreaped tar zombies accumulated (L1)"
    );
}

#[test]
fn run_remote_over_cap_stdout_is_a_typed_cap_error_not_a_timeout() {
    // L2 hostile regression: pre-fix stdout was read only AFTER the wait —
    // a remote writing more than the ~64 KiB pipe buffer blocked on write
    // before exiting, nobody drained, the deadline fired: "timed out"
    // instead of the cap error, and the 1 MiB cap branch was unreachable
    // dead code. The fix drains stdout CONCURRENTLY through a bounded
    // reader: the typed cap outcome wins, delivered at the deadline —
    // never a stall past it.
    let dir = TempDir::new("l2-cap");
    let b = backend(
        ScriptedSpawner::new(SshScript::Flood(2 * PEER_STATUS_CAP)),
        dir.path(),
    );
    let started = std::time::Instant::now();
    let err = b
        .run_remote("decode-host-1", "cat /r/s.json", Duration::from_millis(500))
        .expect_err("over-cap flood");
    let elapsed = started.elapsed();
    assert_eq!(err.message, "hook peer status too large");
    assert!(
        elapsed < Duration::from_secs(3),
        "leg took {elapsed:?} — the cap outcome must arrive at the deadline, not a stall past it"
    );
}

#[test]
fn run_remote_stdout_boundary_is_the_declared_cap() {
    // The cap semantics are unchanged (one byte over is the overflow):
    // exactly-cap is a legal status payload; cap+1 is not.
    let dir = TempDir::new("l2-boundary");
    let b = backend(
        ScriptedSpawner::new(SshScript::FloodExit(PEER_STATUS_CAP)),
        dir.path(),
    );
    let out = b
        .run_remote("decode-host-1", "cat /r/s.json", Duration::from_secs(5))
        .expect("exactly-cap status is legal");
    assert_eq!(out.len(), PEER_STATUS_CAP);

    let b2 = backend(
        ScriptedSpawner::new(SshScript::FloodExit(PEER_STATUS_CAP + 1)),
        dir.path(),
    );
    let err = b2
        .run_remote("decode-host-1", "cat /r/s.json", Duration::from_secs(5))
        .expect_err("one byte over the cap");
    assert_eq!(err.message, "hook peer status too large");
}

#[test]
fn run_remote_small_stdout_and_exit_codes_are_unchanged() {
    // Success + non-zero-exit legs keep their typed shapes (the concurrent
    // drain must not perturb the happy path or the exit-status fold).
    let dir = TempDir::new("l2-basic");
    let b = backend(ScriptedSpawner::new(SshScript::FloodExit(12)), dir.path());
    let out = b
        .run_remote("decode-host-1", "cat /r/s.json", Duration::from_secs(5))
        .expect("small status ok");
    assert_eq!(out.len(), 12);

    let b2 = backend(ScriptedSpawner::new(SshScript::ExitFail), dir.path());
    let err = b2
        .run_remote("decode-host-1", "cat /r/s.json", Duration::from_secs(5))
        .expect_err("non-zero ssh exit");
    assert_eq!(err.message, "hook peer transport failed");
}

#[test]
fn hostile_stage_file_names_are_refused_before_any_spawn() {
    // N4 hostile regression: the seam is `pub` — `tar -cf - <file_name>`
    // with a leading `-` parses as a TAR OPTION (GNU tar), and `/`/`..`-
    // bearing names escape the local_dir the seam is contracted to
    // archive. The in-repo caller stages an internally-minted basename,
    // but the boundary enforces it: refuse BEFORE the spawn (pre-fix the
    // hostile name reached tar).
    let dir = TempDir::new("n4-names");
    let local = dir.path().join("orsi_cmd_1.json");
    std::fs::write(&local, b"{}").expect("seed");
    for name in [
        "-x",
        "-cf",
        "",
        "sub/file",
        "../esc",
        "a/..",
        "-oProxyCommand=x",
    ] {
        let spawner = ScriptedSpawner::new(SshScript::FailSpawn);
        let b = backend(spawner.clone(), dir.path());
        let err = b
            .stage_tar(
                "decode-host-1",
                &dir.path().to_string_lossy(),
                dir.path(),
                name,
                Duration::from_secs(1),
            )
            .expect_err(name);
        assert_eq!(err.message, "hook peer staging failed");
        assert!(
            spawner.spawns().is_empty(),
            "hostile name {name:?} reached the spawn boundary"
        );
    }
}

#[test]
fn stage_tar_argv_terminates_tar_options_before_the_file() {
    // Shares the L1 zombie-scan lock: this test spawns `tar` too (through
    // the real spawner), and its transient pre-reap zombie could land
    // inside an L1 test's /proc snapshot.
    let _guard = L1_ZOMBIE_LOCK.lock().expect("L1 zombie scan serialized");
    // N4: `--` before the basename — even a future relaxed name rule
    // cannot re-open GNU-tar option injection (workspace.py:122-126
    // parity + the documented `--` deviation).
    let dir = TempDir::new("n4-argv");
    let local = dir.path().join("orsi_cmd_1.json");
    std::fs::write(&local, b"{}").expect("seed");
    let spawner = ScriptedSpawner::new(SshScript::FailSpawn);
    let b = backend(spawner.clone(), dir.path());
    let err = b
        .stage_tar(
            "decode-host-1",
            &dir.path().to_string_lossy(),
            dir.path(),
            "orsi_cmd_1.json",
            Duration::from_secs(1),
        )
        .expect_err("scripted ssh failure");
    assert_eq!(err.message, "hook peer staging failed");
    let tar_call = spawner
        .spawns()
        .into_iter()
        .find(|(p, _)| p == "tar")
        .expect("tar leg attempted");
    assert_eq!(tar_call.1, vec!["-cf", "-", "--", "orsi_cmd_1.json"]);
}
