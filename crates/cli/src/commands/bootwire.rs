//! M4 boot-wiring hand-offs — the boot-side constructors that consume the
//! landed-but-unwired runtime seams (m4-wiring §7 + m4-anchor residual note
//! §3), config-gated so the default boot is BYTE-UNCHANGED.
//!
//! This module owns WIRING only: every constructor here is a pub runtime
//! seam consumed as-is (runtime/llm/evolution sources are read-only for
//! this task). Three families:
//!
//! 1. **ANCHOR** (m4-anchor residual-3): boot anchor-root policy —
//!    `REDSRSI_ANCHOR_DIR` override honored with typed refusals; unset
//!    falls back to the boot-cwd layout but is labelled `BootCwdImplicit`
//!    and carries the loud residual-risk diagnostic the boot must echo
//!    (never silently trusted).
//! 2. **GROUP C** (m4-wiring §7.1): the 1P1D peer-file transport gate
//!    (default inert [`LoopbackPeerTransport`]; `ssh` opt-in with typed
//!    refusals), `LifecyclePulseEngine` + `LifecyclePulseRecovery` (real
//!    restart leg over the boot's spawner/health/hooks trio; golden re-gate
//!    stays the loud [`DeferredGoldenRegate`] until the retest runner
//!    lands), and the 300s quality-seam config with the boot-supplied
//!    served-model name (m4-wiring §6.8 boot-side fix). The hook-channel
//!    selector itself (`boot_hook_channel_for_lifecycle`) is called
//!    directly from `live.rs` — sglang byte-identical, vLLM fail-closed.
//! 3. The observatory collector config passthrough lives in `web.rs`
//!    (its own hard scope).
//!
//! Everything constructed here is INERT until an owner consumes it (the
//! pulse window, quality runs, and 1P1D fan-out are their owners'
//! injection points), so a single-node boot that never reaches them is
//! byte-unchanged.

use std::path::Path;
use std::sync::{Arc, Mutex};

use rsi_runtime::golden::{AnchorRoot, resolve_anchor_dir_with};
use rsi_runtime::hook_channel::{
    HookChannel, HookPeerTransport, LoopbackPeerTransport, SshTransport, SshTransportConfig,
};
use rsi_runtime::lifecycle::{
    DeferredGoldenRegate, EngineLifecycle, LifecyclePulseEngine, LifecyclePulseRecovery,
    PulseRestart, quality_seam_config_for,
};
use rsi_runtime::seam::{HttpSeamConfig, QualityHttpSeam, SeamError};
use rsi_runtime::{RealSpawner, TcpHealthProbe};

use super::live::SendLifecycle;

// ---------------------------------------------------------------------------
// 1. Anchor-root boot policy (m4-anchor residual-3 wiring)
// ---------------------------------------------------------------------------

/// The env key carrying the trusted anchor-root override (re-exported so
/// callers/tests name the SAME constant the resolver validates).
pub const ANCHOR_DIR_ENV: &str = rsi_runtime::golden::ANCHOR_DIR_ENV;

/// Boot anchor resolution (process env). `Err` is the typed refusal
/// (malformed override — the resolver's exact message, which names the env
/// var); boot fails closed on it. `Ok` for [`AnchorDirSource::BootCwdImplicit`]
/// ALWAYS carries the loud residual-risk diagnostic — the boot must echo it.
pub fn resolve_boot_anchor(repo_root: &Path) -> std::result::Result<AnchorRoot, String> {
    resolve_boot_anchor_with(repo_root, std::env::var(ANCHOR_DIR_ENV).ok().as_deref())
}

/// Testable core: same policy with the env value injected (no process env).
pub fn resolve_boot_anchor_with(
    repo_root: &Path,
    env_value: Option<&str>,
) -> std::result::Result<AnchorRoot, String> {
    resolve_anchor_dir_with(repo_root, env_value).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// 2a. 1P1D peer-file transport gate (m4-wiring §7 / T5)
// ---------------------------------------------------------------------------

/// Env key selecting the peer-file transport for the 1P1D SSH legs.
/// Unset / empty / `loopback` → the inert [`LoopbackPeerTransport`]
/// (0-GPU + single-node byte-unchanged: nothing fans out, and even a
/// constructed loopback transport is inert until a `PdHookChannel`
/// consumes it). `ssh` → the real [`SshTransport`] (strict host-key
/// verification — peers must be in the operator's known_hosts; the
/// upstream disable-flag deviation has no bypass here by design).
pub const PEER_TRANSPORT_ENV: &str = "REDSRSI_PEER_TRANSPORT";

/// Optional port override for the `ssh` selection (default: the upstream
/// 2345, run.py:633 — [`SshTransportConfig::default`]).
pub const PEER_SSH_PORT_ENV: &str = "REDSRSI_PEER_SSH_PORT";

/// The gate's decision, separated from construction so the config matrix
/// is testable without ever building (let alone spawning) a transport.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PeerTransportSelection {
    /// Inert loopback staging (default).
    Loopback,
    /// Real ControlMaster SSH legs on `port`.
    Ssh { port: u16 },
}

/// Pure config core: `transport` = [`PEER_TRANSPORT_ENV`], `ssh_port` =
/// [`PEER_SSH_PORT_ENV`]. Unknown values are typed refusals that NEVER
/// echo the supplied value (an env value may carry operator data; the
/// refusal names the KEY, the anchor-resolver precedent).
pub fn peer_transport_selection_with(
    transport: Option<&str>,
    ssh_port: Option<&str>,
) -> std::result::Result<PeerTransportSelection, String> {
    match transport.map(str::trim) {
        None | Some("") | Some("loopback") => Ok(PeerTransportSelection::Loopback),
        Some("ssh") => {
            let default = SshTransportConfig::default();
            let port = match ssh_port.map(str::trim) {
                None | Some("") => default.port,
                Some(p) => p.parse::<u16>().map_err(|_| {
                    format!(
                        "{PEER_SSH_PORT_ENV} must be a valid u16 port — refusing (value not echoed)"
                    )
                })?,
            };
            Ok(PeerTransportSelection::Ssh { port })
        }
        // Unknown values are refused WITHOUT echoing the supplied value
        // (an env value may carry operator data; the refusal names the
        // KEY — the anchor-resolver precedent).
        Some(_) => Err(format!(
            "{PEER_TRANSPORT_ENV} must be 'loopback' or 'ssh' — refusing (value not echoed)"
        )),
    }
}

/// Build the transport for a validated selection. The SSH legs spawn
/// nothing at construction — a constructed transport is inert until a
/// `PdHookChannel` stages/fetches through it. The `ssh` selection
/// fail-closes through [`SshTransportConfig::ensure_control_dir`] (M4
/// secfix-c M3: the ControlPath root must exist 0700 — never
/// world-writable — BEFORE any master can be established; a planted
/// ControlMaster is trusted WITHOUT host-key verification), so a
/// plantable control dir is a boot-time typed refusal, not a
/// first-leg surprise.
pub fn build_peer_transport(
    selection: PeerTransportSelection,
) -> std::result::Result<Arc<dyn HookPeerTransport>, String> {
    match selection {
        PeerTransportSelection::Loopback => Ok(Arc::new(LoopbackPeerTransport::new())),
        PeerTransportSelection::Ssh { port } => {
            let cfg = SshTransportConfig {
                port,
                ..Default::default()
            };
            cfg.ensure_control_dir()
                .map_err(|e| format!("ssh peer transport refused: {}", e.message))?;
            Ok(Arc::new(SshTransport::new(cfg)))
        }
    }
}

/// Boot entry point: read the process env, gate, build. Fails closed on a
/// malformed config (typed refusal — the boot never proceeds with a
/// half-configured peer transport).
pub fn boot_peer_transport() -> std::result::Result<Arc<dyn HookPeerTransport>, String> {
    let selection = peer_transport_selection_with(
        std::env::var(PEER_TRANSPORT_ENV).ok().as_deref(),
        std::env::var(PEER_SSH_PORT_ENV).ok().as_deref(),
    )?;
    build_peer_transport(selection)
}

// ---------------------------------------------------------------------------
// 2b. Group-C boot composition (pulse engine / recovery / quality seam)
// ---------------------------------------------------------------------------

/// Real restart leg for [`LifecyclePulseRecovery`] (profiling.py:154-158
/// needs the lifecycle restart, which only the boot owns): the boot's own
/// spawner/health/hooks trio — the exact path
/// [`super::live::LiveMeasurements::restart_server`] uses (one restart
/// vocabulary per process).
pub struct LifecycleRestartLeg {
    lifecycle: Arc<Mutex<SendLifecycle>>,
    hooks: Arc<dyn HookChannel>,
}

impl LifecycleRestartLeg {
    #[must_use]
    pub fn new(lifecycle: Arc<Mutex<SendLifecycle>>, hooks: Arc<dyn HookChannel>) -> Self {
        Self { lifecycle, hooks }
    }
}

impl PulseRestart for LifecycleRestartLeg {
    fn restart_server(&self) -> std::result::Result<(), SeamError> {
        let mut lc = self
            .lifecycle
            .lock()
            .map_err(|_| SeamError::new("lifecycle state poisoned"))?;
        lc.engine_mut()
            .start_or_restart_server(&RealSpawner, &TcpHealthProbe, Some(self.hooks.as_ref()))
            .map_err(|e| SeamError::new(format!("engine restart failed: {e}")))
    }
}

/// Boot quality-seam config (m4-wiring §6.8 boot-side fix). The runtime's
/// [`quality_seam_config_for`] resolves the served model from the lifecycle
/// spec (N3: `served_model_name || model || model_path`, typed refusal when
/// all absent — an empty model can never reach a live seam); the boot owner
/// may still OVERRIDE the resolved name with the served name it knows. An
/// empty/unknown boot input keeps the runtime resolution (never fabricated).
pub fn quality_seam_config_boot(
    lifecycle: &EngineLifecycle,
    served_model: &str,
) -> std::result::Result<HttpSeamConfig, SeamError> {
    let mut cfg = quality_seam_config_for(lifecycle)?;
    if !served_model.is_empty() {
        cfg.model = served_model.to_string();
    }
    Ok(cfg)
}

/// The group-C boot composition (m4-wiring §7.1) — constructed ONCE after
/// a successful engine boot; inert until the pulse window / quality runs /
/// 1P1D fan-out owners consume it. `recovery`'s regate leg is the loud
/// [`DeferredGoldenRegate`] (the golden retest runner is concurrent-owned —
/// an unwired gate can never masquerade as passing).
pub struct GroupCBoot {
    /// Armed at boot for the 1P1D peer leg (m4s4 bench / m4sc gap2
    /// owners consume it; inert loopback until then — default path).
    #[allow(dead_code)]
    pub peer_transport: Arc<dyn HookPeerTransport>,
    pub pulse: LifecyclePulseEngine,
    /// Armed at boot; the retest runner consumes it per run
    /// (m4w §7 item 3 owner).
    #[allow(dead_code)]
    pub recovery: Arc<LifecyclePulseRecovery<LifecycleRestartLeg, DeferredGoldenRegate>>,
    /// Armed at boot with the 300s cadence + boot-supplied served model;
    /// the quality-loop owner consumes it (m4w §7 item 3).
    #[allow(dead_code)]
    pub quality_seam: QualityHttpSeam,
}

/// Boot construction: pulse adapter off the lifecycle's serving endpoint,
/// 300s quality seam with the boot-supplied served model, restart leg over
/// the shared lifecycle + hooks. Typed refusal on a poisoned lifecycle or
/// an invalid quality-seam config (fail closed — no silent 120s fallback).
pub fn group_c_boot(
    peer_transport: Arc<dyn HookPeerTransport>,
    lifecycle: Arc<Mutex<SendLifecycle>>,
    hooks: Arc<dyn HookChannel>,
    served_model: &str,
) -> std::result::Result<GroupCBoot, String> {
    let pulse;
    let quality_seam;
    {
        let lc = lifecycle
            .lock()
            .map_err(|_| "lifecycle state poisoned".to_string())?;
        pulse = LifecyclePulseEngine::from_lifecycle(lc.engine())
            // Group-C N5: the boot wiring point pins every pulse leg to
            // the window's HARD total (PulseConfig::hard_total = budget +
            // 3×leg_grace + settle), on top of the runner-side plan.
            .with_hard_total(rsi_runtime::profiling::PulseConfig::default().hard_total());
        quality_seam = QualityHttpSeam::from_config(
            &quality_seam_config_boot(lc.engine(), served_model).map_err(|e| e.message)?,
        )
        .map_err(|e| e.message)?;
    }
    let recovery = Arc::new(LifecyclePulseRecovery::new(
        LifecycleRestartLeg::new(lifecycle, hooks),
        DeferredGoldenRegate,
    ));
    Ok(GroupCBoot {
        peer_transport,
        pulse,
        recovery,
        quality_seam,
    })
}

// ---------------------------------------------------------------------------
// Tests — hermetic: no engine, no ssh, no GPU, no network beyond loopback
// fakes.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    use rsi_runtime::golden::AnchorDirSource;
    use rsi_runtime::hook_channel::{HookCmd, real_hook_channel_for_lifecycle};
    use rsi_runtime::launch_cfg::LaunchCfg;
    use rsi_runtime::lifecycle::{ADMIN_KEY, LifecycleSpec};
    use rsi_runtime::profiling::PulseEngine as _;
    use rsi_runtime::profiling::PulseRecovery as _;
    use rsi_runtime::workspace::CliSchema;
    use serde_json::{Value, json};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = COUNTER.fetch_add(1, Ordering::SeqCst);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "rsi-bootwire-{tag}-{}-{nanos}-{n}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).expect("create fixture dir");
            TempDir(dir)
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

    fn spec(kind: &str, port: u16, run_dir: &Path) -> LifecycleSpec {
        LifecycleSpec {
            run_dir: run_dir.to_path_buf(),
            engine_dir: run_dir.join("engine"),
            hook_dir: run_dir.join("hook"),
            csrc_build_dir: run_dir.join("csrc"),
            model_path: run_dir.join("model"),
            python_bin: "python3".to_owned(),
            engine_kind: kind.to_owned(),
            gpu_count: 1,
            port,
            decode_host: None,
            peer_hosts: Vec::new(),
            master_ip: "127.0.0.1".to_owned(),
            bootstrap_port: 8998,
            prefill_port: port,
            decode_port: port,
            custom_launch_cmd: None,
            disable_hot_runtime: false,
            vllm_control_enabled: false,
            launch_cfg: LaunchCfg::new(),
            cli_schema: CliSchema::new(),
            env_overrides: Vec::new(),
            base_env: Vec::new(),
            accelerator_vendor: "nvidia".to_owned(),
            baseline_startup_sec: 0.0,
            weight_resident_only: false,
            resident_prefill_capacity: 0,
            prefill_overrides: Vec::new(),
            decode_overrides: Vec::new(),
        }
    }

    // -----------------------------------------------------------------------
    // 1. Anchor-root boot policy
    // -----------------------------------------------------------------------

    #[test]
    fn anchor_override_matrix_typed_refusals_and_loud_implicit() {
        let root = Path::new("/repo-root-xyz");
        // Unset → boot-cwd layout, labelled implicit, LOUD diagnostic that
        // names the anchor dir + the override to set. Never silent.
        let a = resolve_boot_anchor_with(root, None).expect("implicit fallback");
        assert_eq!(a.source, AnchorDirSource::BootCwdImplicit);
        assert_eq!(a.dir, root.join(".redrsi").join("anchors"));
        let diag = a.diagnostic.as_deref().expect("implicit must be loud");
        assert!(diag.contains(ANCHOR_DIR_ENV), "{diag}");
        assert!(diag.to_ascii_lowercase().contains("implicit"), "{diag}");
        // Explicit override honored — absolute, zero traversal, no
        // diagnostic (operator-chosen root).
        let a = resolve_boot_anchor_with(root, Some("/trusted/outside/repo"))
            .expect("override accepted");
        assert_eq!(a.source, AnchorDirSource::EnvOverride);
        assert_eq!(a.dir, Path::new("/trusted/outside/repo"));
        assert!(a.diagnostic.is_none());
        // Malformed overrides: typed refusals naming the env var.
        for bad in ["", "   ", "relative/path", "/trav/../etc", "/a/.."] {
            let e = resolve_boot_anchor_with(root, Some(bad)).unwrap_err();
            assert!(e.contains(ANCHOR_DIR_ENV), "refusal must name the key: {e}");
            // M3 (bootwire adv-review L1): the value is NEVER echoed — an
            // env value may carry operator data; the refusal names the KEY
            // (the actual anchor-resolver precedent, finally true).
            if !bad.is_empty() {
                assert!(!e.contains(bad), "refusal must not echo the value: {e}");
            }
        }
        // M2 (bootwire adv-review M2): an override lexically INSIDE the
        // repo is plantable-in-clone — the exact case BootCwdImplicit
        // exists to warn about; loud, never silent.
        let e_diag = resolve_boot_anchor_with(root, Some("/repo-root-xyz/.redrsi/evil"))
            .expect("shape-valid override resolves");
        assert_eq!(e_diag.source, AnchorDirSource::EnvOverride);
        let diag = e_diag
            .diagnostic
            .as_deref()
            .expect("in-repo override must be loud");
        assert!(diag.contains("plantable"), "{diag}");
        assert!(diag.contains(ANCHOR_DIR_ENV), "{diag}");
        assert!(diag.contains("/repo-root-xyz/.redrsi/evil"), "{diag}");
    }

    /// The process-env path end-to-end (the exact call `execute_live`
    /// makes). Edition-2024 `unsafe` env mutation, serialized by a mutex —
    /// same precedent as runtime tests/hardware.rs; no other test in this
    /// binary reads these keys.
    #[test]
    fn anchor_process_env_override_honored_end_to_end() {
        static ENV_LOCK: Mutex<()> = Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = TempDir::new("anchor-env");
        // (a) unset → loud BootCwdImplicit through the process-env path.
        unsafe { std::env::remove_var(ANCHOR_DIR_ENV) };
        let a = resolve_boot_anchor(tmp.path()).expect("implicit fallback");
        assert_eq!(a.source, AnchorDirSource::BootCwdImplicit);
        assert!(a.diagnostic.is_some(), "unset must stay loud");
        // (b) override OUTSIDE the repo → honored (dir + provenance +
        // silence: an operator-chosen trusted root is the close-out).
        let outside = TempDir::new("anchor-outside");
        let trusted = outside.path().join("trusted-anchors");
        unsafe { std::env::set_var(ANCHOR_DIR_ENV, &trusted) };
        let a = resolve_boot_anchor(tmp.path()).expect("override accepted");
        assert_eq!(a.source, AnchorDirSource::EnvOverride);
        assert_eq!(a.dir, trusted);
        assert!(a.diagnostic.is_none());
        // (b2) override lexically INSIDE the repo root → still honored
        // but LOUD (M2: plantable-in-clone, never silent).
        let in_repo = tmp.path().join("in-repo-anchors");
        unsafe { std::env::set_var(ANCHOR_DIR_ENV, &in_repo) };
        let a = resolve_boot_anchor(tmp.path()).expect("override accepted");
        assert_eq!(a.dir, in_repo);
        assert!(
            a.diagnostic.is_some(),
            "in-repo override must carry the residual-risk diagnostic"
        );
        // (c) malformed override → typed refusal through the env path.
        unsafe { std::env::set_var(ANCHOR_DIR_ENV, "not-absolute") };
        let e = resolve_boot_anchor(tmp.path()).unwrap_err();
        assert!(e.contains(ANCHOR_DIR_ENV), "{e}");
        // M3: the refusal never echoes the supplied value.
        assert!(!e.contains("not-absolute"), "{e}");
        unsafe { std::env::remove_var(ANCHOR_DIR_ENV) };
    }

    // -----------------------------------------------------------------------
    // 2a. Peer-transport gate
    // -----------------------------------------------------------------------

    #[test]
    fn peer_transport_gate_default_inert_ssh_gated_refusals_not_echoed() {
        // Default (unset/empty/loopback) → inert loopback — the 0-GPU /
        // single-node byte-unchanged selection.
        for v in [None, Some(""), Some("   "), Some("loopback")] {
            assert_eq!(
                peer_transport_selection_with(v, None).expect("default accepted"),
                PeerTransportSelection::Loopback,
                "{v:?} must select loopback"
            );
        }
        // ssh opt-in → real transport selection (upstream default port).
        assert_eq!(
            peer_transport_selection_with(Some("ssh"), None).expect("ssh"),
            PeerTransportSelection::Ssh { port: 2345 }
        );
        assert_eq!(
            peer_transport_selection_with(Some(" ssh "), Some(" 7000 ")).expect("ssh trimmed"),
            PeerTransportSelection::Ssh { port: 7000 }
        );
        assert_eq!(
            peer_transport_selection_with(Some("ssh"), Some("")).expect("blank port = default"),
            PeerTransportSelection::Ssh { port: 2345 }
        );
        // Typed refusals: bad port + unknown transport value — never echo
        // the supplied value, always name the env key.
        let e = peer_transport_selection_with(Some("ssh"), Some("not-a-port")).unwrap_err();
        assert!(e.contains(PEER_SSH_PORT_ENV), "{e}");
        assert!(
            !e.contains("not-a-port"),
            "refusal must not echo the value: {e}"
        );
        let e = peer_transport_selection_with(Some("bogus-value"), None).unwrap_err();
        assert!(e.contains(PEER_TRANSPORT_ENV), "{e}");
        assert!(
            !e.contains("bogus-value"),
            "refusal must not echo the value: {e}"
        );
    }

    #[test]
    fn loopback_transport_is_inert_and_spawn_free() {
        let tmp = TempDir::new("loopback-transport");
        let local = tmp.path().join("orsi_cmd_x.json");
        std::fs::write(&local, b"{}").expect("seed file");
        let t = build_peer_transport(PeerTransportSelection::Loopback)
            .expect("loopback builds (inert, spawn-free)");
        // Unmapped peer → typed loopback failure, NOTHING spawned (the
        // real backend would only spawn on an ssh selection).
        let e = t.stage_file("peer-without-map", &local).unwrap_err();
        assert_eq!(e.message, "hook peer staging failed");
        // boot_peer_transport with no env → same inert default.
        // (Env keys are untouched here; the pure core above pins the gate.)
    }

    // -----------------------------------------------------------------------
    // 2b. Hook-channel selector — sglang byte-identical, vLLM fail-closed
    // -----------------------------------------------------------------------

    /// Loopback fake engine speaking the sglang hook wire: records every
    /// request (path, auth, body) + the staged cmd file it sees, answers
    /// `/set_internal_state` truthy after writing the status file the
    /// channel reads back. Nonblocking accept + stop flag (the §6.9
    /// blocking-accept hang lesson).
    struct FakeHookEngine {
        port: u16,
        stop: Arc<AtomicBool>,
        requests: Arc<Mutex<Vec<(String, String, Value)>>>,
        cmd_files: Arc<Mutex<Vec<Value>>>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl FakeHookEngine {
        fn start(run_dir: &Path) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
            let port = listener.local_addr().expect("addr").port();
            listener.set_nonblocking(true).expect("nonblocking");
            let stop = Arc::new(AtomicBool::new(false));
            let requests: Arc<Mutex<Vec<(String, String, Value)>>> =
                Arc::new(Mutex::new(Vec::new()));
            let cmd_files: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
            let (stop2, req2, cmd2, dir2) = (
                stop.clone(),
                requests.clone(),
                cmd_files.clone(),
                run_dir.to_path_buf(),
            );
            let handle = thread::spawn(move || {
                while !stop2.load(Ordering::Relaxed) {
                    let Ok((mut stream, _)) = listener.accept() else {
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    };
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let mut raw = Vec::new();
                    let mut buf = [0u8; 1024];
                    let head_end = loop {
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            let head = String::from_utf8_lossy(&raw[..pos]).to_ascii_lowercase();
                            let clen: usize = head
                                .lines()
                                .find(|l| l.starts_with("content-length:"))
                                .and_then(|l| l.split(':').nth(1))
                                .and_then(|v| v.trim().parse().ok())
                                .unwrap_or(0);
                            if raw.len() >= pos + 4 + clen {
                                break pos;
                            }
                        }
                        match stream.read(&mut buf) {
                            Ok(0) | Err(_) => break raw.len(),
                            Ok(n) => {
                                raw.extend_from_slice(&buf[..n]);
                                if raw.len() > 256 * 1024 {
                                    break raw.len();
                                }
                            }
                        }
                    };
                    let head = String::from_utf8_lossy(&raw[..head_end.min(raw.len())]).to_string();
                    let body = raw[head_end.min(raw.len()) + 4..].to_vec();
                    let mut path = String::new();
                    let mut auth = String::new();
                    for line in head.lines() {
                        let lower = line.to_ascii_lowercase();
                        if let Some(rest) = line.strip_prefix("POST ") {
                            path = rest.split_whitespace().next().unwrap_or("").to_string();
                        } else if lower.starts_with("authorization:") {
                            auth = line["authorization:".len()..].trim().to_string();
                        }
                    }
                    let body_val: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    if path == "/set_internal_state" {
                        // Record the staged cmd file the fake engine would
                        // act on (byte comparison between the two channels).
                        if let Some(nonce) = body_val
                            .get("server_args")
                            .and_then(|s| s.get("__orsi_cmd_nonce__"))
                            .and_then(Value::as_i64)
                            && let Ok(text) =
                                std::fs::read_to_string(dir2.join(format!("orsi_cmd_{nonce}.json")))
                            && let Ok(v) = serde_json::from_str::<Value>(&text)
                        {
                            cmd2.lock().expect("cmd log").push(v);
                        }
                        // Answer like the engine: write the status file the
                        // channel reads back, then a truthy reply.
                        if let Some(nonce) = body_val
                            .get("server_args")
                            .and_then(|s| s.get("__orsi_cmd_nonce__"))
                            .and_then(Value::as_i64)
                        {
                            let _ = std::fs::write(
                                dir2.join(format!("hook_status_{nonce}.json")),
                                br#"{"ok":true}"#,
                            );
                        }
                    }
                    req2.lock().expect("req log").push((path, auth, body_val));
                    let resp = br#"{"text":"ok"}"#.to_vec();
                    let mut out = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        resp.len()
                    )
                    .into_bytes();
                    out.extend_from_slice(&resp);
                    let _ = stream.write_all(&out);
                    let _ = stream.flush();
                }
            });
            FakeHookEngine {
                port,
                stop,
                requests,
                cmd_files,
                handle: Some(handle),
            }
        }

        fn requests(&self) -> Vec<(String, String, Value)> {
            self.requests.lock().expect("req log").clone()
        }

        fn cmd_files(&self) -> Vec<Value> {
            self.cmd_files.lock().expect("cmd log").clone()
        }
    }

    impl Drop for FakeHookEngine {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    /// Strip the per-send-unique fields (µs nonce + the status path that
    /// embeds it) so the two channels' wire bytes are comparable.
    fn strip_volatile(mut v: Value) -> Value {
        if let Some(obj) = v.as_object_mut() {
            obj.remove("status_file");
            if let Some(sa) = obj.get_mut("server_args").and_then(Value::as_object_mut) {
                sa.remove("__orsi_cmd_nonce__");
            }
        }
        v
    }

    #[test]
    fn sglang_boot_channel_selector_is_byte_identical_to_direct_construction() {
        let tmp = TempDir::new("sglang-identical");
        let run_dir = tmp.path().join("run");
        std::fs::create_dir_all(&run_dir).expect("run dir");
        let fake = FakeHookEngine::start(&run_dir);
        let lc = EngineLifecycle::new(spec("sglang", fake.port, &run_dir));
        // The CLI boot call (selector) vs the pre-M4 direct constructor.
        let via_selector =
            rsi_runtime::boot_hook_channel_for_lifecycle(&lc).expect("sglang selector");
        let via_direct: Arc<dyn HookChannel> = Arc::new(real_hook_channel_for_lifecycle(&lc));
        let cmd = HookCmd::new("ping");
        let r1 = via_selector
            .send(&cmd, Duration::from_secs(5))
            .expect("selector send");
        let r2 = via_direct
            .send(&cmd, Duration::from_secs(5))
            .expect("direct send");
        assert!(r1.ok && r2.ok, "both channels must fold ok");
        assert_eq!(r1.info, r2.info);
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 2, "exactly one POST per send");
        // Same endpoint, same admin bearer, same body shape (nonce aside).
        assert_eq!(reqs[0].0, "/set_internal_state");
        assert_eq!(reqs[1].0, reqs[0].0);
        assert_eq!(reqs[0].1, format!("Bearer {ADMIN_KEY}"));
        assert_eq!(reqs[1].1, reqs[0].1);
        assert_eq!(
            strip_volatile(reqs[0].2.clone()),
            strip_volatile(reqs[1].2.clone())
        );
        // And the staged cmd files the engine acts on are identical.
        let cmds = fake.cmd_files();
        assert_eq!(cmds.len(), 2);
        assert_eq!(
            strip_volatile(cmds[0].clone()),
            strip_volatile(cmds[1].clone())
        );
    }

    #[test]
    fn vllm_and_unknown_kinds_fail_closed_without_echo() {
        let tmp = TempDir::new("selector-refusals");
        let run_dir = tmp.path().join("run");
        std::fs::create_dir_all(&run_dir).expect("run dir");
        // vllm without the control extension: no hook surface exists —
        // refuse instead of passing an sglang-shaped channel.
        let mut s = spec("vllm", 31337, &run_dir);
        s.vllm_control_enabled = false;
        let lc = EngineLifecycle::new(s);
        let e = rsi_runtime::boot_hook_channel_for_lifecycle(&lc)
            .err()
            .expect("typed refusal");
        assert!(
            e.to_string().contains("vllm_control_enabled"),
            "refusal must name the config gate: {e}"
        );
        // vllm WITH the extension but unbooted (empty bearer): the
        // entrypoint 401s empty-token calls — refuse, construct post-boot.
        let mut s = spec("vllm", 31338, &run_dir);
        s.vllm_control_enabled = true;
        let lc = EngineLifecycle::new(s);
        let e = rsi_runtime::boot_hook_channel_for_lifecycle(&lc)
            .err()
            .expect("typed refusal");
        assert!(e.to_string().contains("control token"), "{e}");
        // Unknown kind: refused WITHOUT echoing the kind (sanitized).
        let lc = EngineLifecycle::new(spec("triton-kind", 31339, &run_dir));
        let e = rsi_runtime::boot_hook_channel_for_lifecycle(&lc)
            .err()
            .expect("typed refusal");
        assert!(e.to_string().contains("unknown engine kind"), "{e}");
        assert!(
            !e.to_string().contains("triton-kind"),
            "refusal must not echo the kind: {e}"
        );
    }

    #[test]
    fn disable_hot_runtime_kill_switch_refuses_the_selector() {
        // secfix-c L3: the operator's inert kill switch gates the BOOT
        // selector — handing back a live channel would let the config
        // flip a leg on (nonce cmd-file writes + engine POSTs) after the
        // operator asked for inert. Typed refusal, fixed text.
        let tmp = TempDir::new("kill-switch");
        let run_dir = tmp.path().join("run");
        std::fs::create_dir_all(&run_dir).expect("run dir");
        let mut s = spec("sglang", 31337, &run_dir);
        s.disable_hot_runtime = true;
        let lc = EngineLifecycle::new(s);
        let e = rsi_runtime::boot_hook_channel_for_lifecycle(&lc)
            .err()
            .expect("typed refusal");
        assert!(
            e.to_string().contains("hot runtime disabled"),
            "refusal must name the kill switch: {e}"
        );
        // Layering: the gate is a BOOT policy on the selector — the direct
        // constructor stays ungated (the wire itself is unchanged).
        let _direct = real_hook_channel_for_lifecycle(&lc);
    }

    // -----------------------------------------------------------------------
    // 2c. Quality seam config + recovery composition + full boot arm
    // -----------------------------------------------------------------------

    #[test]
    fn quality_boot_config_supplies_served_model_and_pins_300s() {
        let tmp = TempDir::new("quality-cfg");
        let run_dir = tmp.path().join("run");
        std::fs::create_dir_all(&run_dir).expect("run dir");
        let lc = EngineLifecycle::new(spec("sglang", 31337, &run_dir));
        let cfg = quality_seam_config_boot(&lc, "served-model-x").expect("spec resolves");
        // §6.8 fix: the served name rides (an empty model 400s at vLLM).
        assert_eq!(cfg.model, "served-model-x");
        // 300s parity (quality_retest.py:133) — not the 120s default.
        assert_eq!(cfg.timeout, Duration::from_secs(300));
        assert_eq!(cfg.base_url, "http://127.0.0.1:31337");
        assert!(cfg.token.is_none(), "quality legs are unauthenticated");
        assert_eq!(cfg.engine_kind, "sglang");
        assert!(QualityHttpSeam::from_config(&cfg).is_ok());
        // vLLM kind: same fix applies (the kind the bug bit).
        let lcv = EngineLifecycle::new(spec("vllm", 31338, &run_dir));
        let cfgv = quality_seam_config_boot(&lcv, "served-v").expect("spec resolves");
        assert_eq!(cfgv.model, "served-v");
        assert_eq!(cfgv.engine_kind, "vllm");
        assert!(QualityHttpSeam::from_config(&cfgv).is_ok());
        // Unknown served name (empty boot input): the RUNTIME resolution
        // stands (N3 — spec's model_path; the boot layer can no longer
        // ship an empty model even if the runtime regressed).
        let cfg2 = quality_seam_config_boot(&lc, "").expect("model_path resolves");
        assert_eq!(cfg2.model, run_dir.join("model").to_string_lossy());
    }

    struct RestartOk;
    struct RestartBoom;

    impl PulseRestart for RestartOk {
        fn restart_server(&self) -> std::result::Result<(), SeamError> {
            Ok(())
        }
    }

    impl PulseRestart for RestartBoom {
        fn restart_server(&self) -> std::result::Result<(), SeamError> {
            Err(SeamError::new("engine restart failed: boom"))
        }
    }

    #[test]
    fn pulse_recovery_regate_defers_loudly_restart_errors_propagate() {
        // Regate unwired until the retest runner lands: a refused barrier
        // can never masquerade as a passing numerical gate.
        let rec = LifecyclePulseRecovery::new(RestartOk, DeferredGoldenRegate);
        let e = rec.restart_and_regate().unwrap_err();
        assert!(
            e.message.contains("golden re-gate not wired"),
            "{}",
            e.message
        );
        // Restart Err propagates exactly as upstream's uncaught branch
        // does (regate never reached).
        let rec = LifecyclePulseRecovery::new(RestartBoom, DeferredGoldenRegate);
        let e = rec.restart_and_regate().unwrap_err();
        assert!(e.message.contains("engine restart failed"), "{}", e.message);
    }

    #[test]
    fn group_c_boot_arms_inert_seams_from_one_lifecycle() {
        let tmp = TempDir::new("group-c-arm");
        let run_dir = tmp.path().join("run");
        std::fs::create_dir_all(&run_dir).expect("run dir");
        // A channel built off the same lifecycle (inert until send()).
        let probe = EngineLifecycle::new(spec("sglang", 31337, &run_dir));
        let hooks: Arc<dyn HookChannel> = Arc::new(real_hook_channel_for_lifecycle(&probe));
        drop(probe);
        let lifecycle = Arc::new(Mutex::new(SendLifecycle::new(EngineLifecycle::new(spec(
            "sglang", 31337, &run_dir,
        )))));
        let boot = group_c_boot(
            Arc::new(LoopbackPeerTransport::new()),
            lifecycle,
            hooks,
            "served-model-x",
        )
        .expect("boot arms");
        // Pulse adapter off the lifecycle's serving endpoint.
        assert_eq!(boot.pulse.endpoint_label(), "127.0.0.1:31337");
        // Recovery is composed; its regate leg refuses loudly when reached
        // (restart leg would spawn — not exercised here).
        let rec: &Arc<LifecyclePulseRecovery<LifecycleRestartLeg, DeferredGoldenRegate>> =
            &boot.recovery;
        let _ = rec;
        // Everything constructed: the struct fields exist and the quality
        // seam validated through HttpSeam::from_config inside the ctor.
        let _ = &boot.quality_seam;
        let _ = json!({});
    }
}
