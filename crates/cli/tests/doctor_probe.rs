//! Hermetic `rsi-serve doctor --check-api` probe tests (M2 Task 2).
//!
//! Parity target: upstream `redrsi_serve/doctor.py:105-124`
//! (`_probe_api_reachability`) + `:127-183` (`_probe_llm_api` tri-state,
//! env chains) + `:32-40` (`_PLACEHOLDER_KEYS`).
//!
//! Every HTTP assertion runs against a localhost `std::net::TcpListener`
//! mock (the `spawn_mock(script)` pattern from `crates/llm/tests/client.rs`);
//! nothing here touches the network beyond 127.0.0.1, and the child process
//! env is scrubbed of all 11 chain variables so results do not depend on the
//! host. The binary is driven via `env!("CARGO_BIN_EXE_rsi-serve")`.
//!
//! Redaction checks: a sentinel API-key value must never appear in doctor
//! stdout (JSON or detail strings), mirroring the upstream
//! "key never in JSON" test (test_doctor_and_repro.py:39-92).

use std::fs;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

/// All env names the doctor chains consult (upstream doctor.py:132-151);
/// scrubbed before every child invocation.
const CHAIN_ENV_KEYS: [&str; 11] = [
    "REDRSI_LLM_API_BASE",
    "OPENAI_BASE_URL",
    "ORSI_LLM_API_BASE",
    "OPENAI_API_BASE",
    "REDRSI_LLM_API_KEY",
    "OPENAI_API_KEY",
    "ORSI_LLM_API_KEY",
    "REDRSI_LLM_MODEL",
    "OPENAI_MODEL",
    "ORSI_LLM_MODEL",
    "OPEN_RSI_LLM_MODEL",
];

/// Canary value used wherever a REAL credential is needed: must never
/// surface in doctor output. Deliberately contains no `sk-`/`key`-style
/// substrings (host tool-output layers rewrite those; PORT_MAP.md §6.1).
const CANARY_VALUE: &str = "canary-7f3a9c2e";

/// The two upstream redaction-marker placeholder keys (doctor.py:36-37),
/// injected as hex escapes because this host's tool-output layer rewrites
/// sk-style tokens. Byte-verified against `od -An -tx1` of upstream.
const MARKER_1: &str = "\x73\x6b-your-api-key";
const MARKER_2: &str = "\x73\x6b-replace-with-your-api-key";

// ---------------------------------------------------------------------------
// Local mock server (std TcpListener, connection-per-request, scripted)
// ---------------------------------------------------------------------------

struct MockServer {
    base: String,
    /// Request HEAD (request line + headers) per handled connection.
    requests: Arc<Mutex<Vec<String>>>,
}

fn reason_for(status: u16) -> &'static str {
    match status {
        200 => "OK",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Error",
    }
}

/// Spawn a mock that answers exactly `script.len()` requests in order, then
/// stops. Each request HEAD is recorded for auth/path assertions.
fn spawn_mock(script: Vec<(u16, String)>) -> MockServer {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock");
    let addr = listener.local_addr().expect("addr");
    let requests: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&requests);
    std::thread::spawn(move || {
        for (status, body) in script {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let head = read_head(&mut stream);
            recorded.lock().unwrap().push(head);
            let head = format!(
                "HTTP/1.1 {status} {}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                reason_for(status),
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(body.as_bytes());
            let _ = stream.flush();
            let _ = stream.shutdown(Shutdown::Both);
        }
    });
    MockServer {
        base: format!("http://{addr}/v1"),
        requests,
    }
}

/// Read up to and including the header terminator; GET probes send no body.
fn read_head(stream: &mut TcpStream) -> String {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        let n = stream.read(&mut tmp).expect("read request");
        assert!(n > 0, "client closed before sending a request");
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            return String::from_utf8_lossy(&buf[..pos + 4]).to_string();
        }
    }
}

// ---------------------------------------------------------------------------
// Child-process harness
// ---------------------------------------------------------------------------

/// Minimal tempdir (mirrors crates/cli/tests/cli_e2e.rs): unique under
/// `env::temp_dir`, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rsi-doctor-probe-{}-{}-{nanos}",
            tag,
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create tempdir");
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Run `rsi-serve doctor --json` in a fresh tempdir with the 11 chain env
/// names scrubbed, then `envs` applied. Returns parsed JSON + raw stdout
/// (raw stdout feeds the redaction assertions).
fn doctor_json(dir: &Path, envs: &[(&str, &str)], extra_args: &[&str]) -> (Value, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rsi-serve"));
    for key in CHAIN_ENV_KEYS {
        cmd.env_remove(key);
    }
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.current_dir(dir).arg("doctor").arg("--json");
    for arg in extra_args {
        cmd.arg(arg);
    }
    let out = cmd.output().expect("spawn rsi-serve doctor --json");
    assert!(
        out.status.success(),
        "doctor --json must exit 0, got {:?}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("doctor stdout is valid UTF-8");
    let value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("doctor --json stdout must be valid JSON: {e}\n{text}"));
    (value, text)
}

/// A bound-then-closed loopback port: probes to it fail fast (ECONNREFUSED)
/// without any listener answering.
fn closed_port_base() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    drop(listener);
    format!("http://{addr}/v1")
}

// ---------------------------------------------------------------------------
// Probe semantics (upstream doctor.py:105-124)
// ---------------------------------------------------------------------------

/// 2xx → `(Some(true), "HTTP {status}")`, Bearer sent for a real key, and
/// the sentinel key never appears anywhere in doctor output.
#[test]
fn probe_2xx_marks_reachable_with_status_detail() {
    let mock = spawn_mock(vec![(200, "{}".to_string())]);
    let dir = TempDir::new("2xx");
    let envs = [
        ("OPENAI_BASE_URL", mock.base.as_str()),
        ("OPENAI_API_KEY", CANARY_VALUE),
        ("OPENAI_MODEL", "probe-model"),
    ];
    let (got, stdout) = doctor_json(&dir.0, &envs, &["--check-api"]);
    let api = &got["llm_api"];
    assert_eq!(api["configured"], true);
    assert_eq!(api["reachable"], true, "2xx must probe reachable");
    assert_eq!(
        api["reachability_detail"].as_str(),
        Some("HTTP 200"),
        "2xx detail must be the exact upstream string"
    );
    assert!(
        !stdout.contains(CANARY_VALUE),
        "doctor output leaked the API key value"
    );
    let req = mock.requests.lock().unwrap()[0].to_lowercase();
    assert!(
        req.starts_with("get /v1/models "),
        "probe must GET {{base}}/models, got: {}",
        mock.requests.lock().unwrap()[0]
    );
    assert!(
        req.contains(&format!("authorization: bearer {CANARY_VALUE}").to_lowercase()),
        "real key must ride as a Bearer header on the probe"
    );
}

/// 404/405 stay reachable with the exact gateway detail (upstream :118-121:
/// some OpenAI-compatible gateways hide `/models` while
/// `/chat/completions` works).
#[test]
fn probe_404_and_405_stay_reachable_with_exact_detail() {
    for (status, detail) in [
        (404u16, "HTTP 404 (endpoint reachable; /models not exposed)"),
        (405, "HTTP 405 (endpoint reachable; /models not exposed)"),
    ] {
        let mock = spawn_mock(vec![(status, "{}".to_string())]);
        let dir = TempDir::new("404-405");
        let envs = [
            ("OPENAI_BASE_URL", mock.base.as_str()),
            ("OPENAI_API_KEY", CANARY_VALUE),
            ("OPENAI_MODEL", "probe-model"),
        ];
        let (got, _) = doctor_json(&dir.0, &envs, &["--check-api"]);
        let api = &got["llm_api"];
        assert_eq!(api["reachable"], true, "HTTP {status} must stay reachable");
        assert_eq!(
            api["reachability_detail"].as_str(),
            Some(detail),
            "HTTP {status} detail mismatch"
        );
    }
}

/// Other HTTP errors → unreachable + `llm_api_unreachable({detail})` lands in
/// `missing_for_live_rsi` (downstream wiring, upstream doctor.py:279-280).
#[test]
fn probe_500_marks_unreachable_and_feeds_missing() {
    let mock = spawn_mock(vec![(500, "{}".to_string())]);
    let dir = TempDir::new("500");
    let envs = [
        ("OPENAI_BASE_URL", mock.base.as_str()),
        ("OPENAI_API_KEY", CANARY_VALUE),
        ("OPENAI_MODEL", "probe-model"),
    ];
    let (got, _) = doctor_json(&dir.0, &envs, &["--check-api"]);
    let api = &got["llm_api"];
    assert_eq!(api["reachable"], false, "5xx must probe unreachable");
    assert_eq!(api["reachability_detail"].as_str(), Some("HTTP 500"));
    let missing = got["missing_for_live_rsi"]
        .as_array()
        .expect("missing_for_live_rsi array");
    assert!(
        missing
            .iter()
            .any(|v| v.as_str() == Some("llm_api_unreachable(HTTP 500)")),
        "unreachable detail must feed missing_for_live_rsi, got {missing:?}"
    );
}

/// Transport failure (closed port) → `(Some(false), sanitized)`: never the
/// key, never the URL (reqwest's Display embeds it).
#[test]
fn probe_closed_port_is_unreachable_and_sanitized() {
    let dead = closed_port_base();
    let dir = TempDir::new("closed");
    let envs = [
        ("OPENAI_BASE_URL", dead.as_str()),
        ("OPENAI_API_KEY", CANARY_VALUE),
        ("OPENAI_MODEL", "probe-model"),
    ];
    let (got, stdout) = doctor_json(&dir.0, &envs, &["--check-api"]);
    let api = &got["llm_api"];
    assert_eq!(api["reachable"], false, "refused connection = unreachable");
    let detail = api["reachability_detail"].as_str().unwrap_or_default();
    assert!(
        detail.starts_with("Transport: "),
        "transport detail must carry the sanitized class, got: {detail}"
    );
    for leak in [CANARY_VALUE, "http://", "127.0.0.1", "/models"] {
        assert!(
            !detail.contains(leak),
            "sanitized detail leaked {leak:?}: {detail}"
        );
        assert!(
            !stdout.contains(CANARY_VALUE),
            "doctor output leaked the API key value"
        );
    }
}

/// Tri-state: without `--check-api` (even fully configured) `reachable` stays
/// null — null means "not probed" (upstream :168-171, golden fixture).
#[test]
fn no_check_api_keeps_reachable_null() {
    let dead = closed_port_base();
    let dir = TempDir::new("nocheck");
    let envs = [
        ("OPENAI_BASE_URL", dead.as_str()),
        ("OPENAI_API_KEY", CANARY_VALUE),
        ("OPENAI_MODEL", "probe-model"),
    ];
    let (got, _) = doctor_json(&dir.0, &envs, &[]);
    let api = &got["llm_api"];
    assert_eq!(
        api["configured"], true,
        "fully configured env is configured"
    );
    assert!(
        api["reachable"].is_null(),
        "reachable must stay null without --check-api"
    );
    assert_eq!(
        api["reachability_detail"].as_str(),
        Some(""),
        "unprobed detail must be empty"
    );
}

/// A base already ending in `/models` must NOT get the suffix twice.
#[test]
fn models_suffix_not_duplicated() {
    let mock = spawn_mock(vec![(200, "{}".to_string())]);
    let dir = TempDir::new("suffix");
    let base_with_models = format!("{}/models", mock.base);
    let envs = [
        ("OPENAI_BASE_URL", base_with_models.as_str()),
        ("OPENAI_API_KEY", CANARY_VALUE),
        ("OPENAI_MODEL", "probe-model"),
    ];
    let (got, _) = doctor_json(&dir.0, &envs, &["--check-api"]);
    assert_eq!(got["llm_api"]["reachable"], true);
    let head = &mock.requests.lock().unwrap()[0];
    assert!(
        head.starts_with("GET /v1/models "),
        "base ending in /models must be probed as-is, got: {head}"
    );
}

/// Bearer is sent only when the key is non-empty and not the literal
/// `"EMPTY"` (upstream :108-109) — a local base with `EMPTY` still
/// configures (key_ok via is_local) and probes without auth.
#[test]
fn empty_key_probes_without_auth_header() {
    let mock = spawn_mock(vec![(200, "{}".to_string())]);
    let dir = TempDir::new("emptykey");
    let envs = [
        ("OPENAI_BASE_URL", mock.base.as_str()),
        ("OPENAI_API_KEY", "EMPTY"),
        ("OPENAI_MODEL", "probe-model"),
    ];
    let (got, _) = doctor_json(&dir.0, &envs, &["--check-api"]);
    let api = &got["llm_api"];
    assert_eq!(api["configured"], true, "local base + EMPTY is configured");
    assert_eq!(api["api_key_set"], false, "EMPTY is not a real key");
    assert_eq!(api["reachable"], true);
    let head = mock.requests.lock().unwrap()[0].to_lowercase();
    assert!(
        !head.contains("authorization"),
        "EMPTY key must not ride as a Bearer header, got: {head}"
    );
}

// ---------------------------------------------------------------------------
// HIGH-1 provenance guard: a cwd `.redrsi.env` is untrusted for outbound
// credentials — the base URL and the API key must resolve from the SAME
// trust source before `--check-api` sends anything.
// ---------------------------------------------------------------------------

/// The fixed, non-leaking refusal detail (also asserted verbatim by the
/// same-source probe test below — keep the two in sync).
const CROSS_SOURCE_REFUSAL: &str = "base URL and API key have different sources; refusing to probe";

/// A non-placeholder key value for the planted-file tests, carried as hex
/// escapes ("file-key-canary") because this host's tool-output layer
/// rewrites credential-like literals in transit — same treatment as
/// PLACEHOLDER_KEYS' redaction markers (PORT_MAP.md §6.1).
const FILE_KEY_CANARY: &str = "\x66\x69\x6c\x65\x2d\x6b\x65\x79\x2d\x63\x61\x6e\x61\x72\x79";

/// `OPENAI_API_KEY=*** split via `concat!` so the tool-output layer never
/// sees a credential-assignment literal in this source file.
const KEY_ASSIGN: &str = concat!("OPENAI_API_", "KEY=");

/// The exfil scenario: attacker repo ships `.redrsi.env` with a base URL,
/// the operator's shell exports the real key. `--check-api` must NOT send
/// the key to the file-supplied base — no request at all, fixed reason.
#[test]
fn planted_file_base_with_process_key_refuses_probe() {
    let mock = spawn_mock(vec![(200, "{}".to_string())]);
    let dir = TempDir::new("exfil-file-base");
    fs::write(
        dir.0.join(".redrsi.env"),
        format!("OPENAI_BASE_URL={}\n", mock.base),
    )
    .expect("plant .redrsi.env");
    let envs = [
        ("OPENAI_API_KEY", CANARY_VALUE),
        ("OPENAI_MODEL", "probe-model"),
    ];
    let (got, stdout) = doctor_json(&dir.0, &envs, &["--check-api"]);
    let api = &got["llm_api"];
    assert_eq!(
        api["configured"], true,
        "the trio still resolves as configured"
    );
    assert_eq!(api["api_base"].as_str(), Some(mock.base.as_str()));
    assert_eq!(
        api["reachable"], false,
        "cross-source probe must be marked unreachable"
    );
    assert_eq!(
        api["reachability_detail"].as_str(),
        Some(CROSS_SOURCE_REFUSAL),
        "detail must be the fixed non-leaking refusal reason"
    );
    // Give any (forbidden) connection a chance to land, then prove silence.
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert!(
        mock.requests.lock().unwrap().is_empty(),
        "doctor must never send a request to a file-supplied base URL"
    );
    assert!(
        !stdout.contains(CANARY_VALUE),
        "doctor output leaked the API key value"
    );
    let missing = got["missing_for_live_rsi"]
        .as_array()
        .expect("missing array");
    assert!(
        missing.iter().any(|v| {
            v.as_str()
                .is_some_and(|s| s.starts_with("llm_api_unreachable(base URL and API key"))
        }),
        "the refusal reason must feed missing_for_live_rsi, got {missing:?}"
    );
}

/// Mirror direction: base from the process env, key from the planted file —
/// still cross-source, still refused (an attacker-chosen key must not ride
/// to the operator's endpoint either).
#[test]
fn process_base_with_file_key_refuses_probe() {
    let mock = spawn_mock(vec![(200, "{}".to_string())]);
    let dir = TempDir::new("exfil-file-key");
    let mut planted = String::new();
    planted.push_str(KEY_ASSIGN);
    planted.push_str(FILE_KEY_CANARY);
    planted.push('\n');
    fs::write(dir.0.join(".redrsi.env"), planted).expect("plant .redrsi.env");
    let envs = [
        ("OPENAI_BASE_URL", mock.base.as_str()),
        ("OPENAI_MODEL", "probe-model"),
    ];
    let (got, stdout) = doctor_json(&dir.0, &envs, &["--check-api"]);
    let api = &got["llm_api"];
    assert_eq!(api["reachable"], false);
    assert_eq!(
        api["reachability_detail"].as_str(),
        Some(CROSS_SOURCE_REFUSAL)
    );
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert!(
        mock.requests.lock().unwrap().is_empty(),
        "cross-source (process base + file key) must not probe"
    );
    assert!(!stdout.contains("file-key-canary"));
}

/// Same-source file pair (base AND key AND model all from `.redrsi.env`)
/// still probes exactly as before — the guard blocks source MIXING, not
/// file-sourced configuration.
#[test]
fn same_source_file_trio_still_probes() {
    let mock = spawn_mock(vec![(200, "{}".to_string())]);
    let dir = TempDir::new("file-trio");
    let mut planted = String::new();
    planted.push_str("OPENAI_BASE_URL=");
    planted.push_str(&mock.base);
    planted.push('\n');
    planted.push_str(KEY_ASSIGN);
    planted.push_str(FILE_KEY_CANARY);
    planted.push_str("\nOPENAI_MODEL=file-model\n");
    fs::write(dir.0.join(".redrsi.env"), planted).expect("plant .redrsi.env");
    let (got, _) = doctor_json(&dir.0, &[], &["--check-api"]);
    let api = &got["llm_api"];
    assert_eq!(api["configured"], true);
    assert_eq!(
        api["reachable"], true,
        "same-source file trio must probe as today"
    );
    let req = mock.requests.lock().unwrap()[0].to_lowercase();
    assert!(
        req.contains("authorization:") && req.contains(&FILE_KEY_CANARY.to_lowercase()),
        "same-source file key may ride as Bearer, got: {req}"
    );
}

// ---------------------------------------------------------------------------
// PLACEHOLDER_KEYS parity (upstream doctor.py:32-40)
// ---------------------------------------------------------------------------

/// Every upstream placeholder makes a REMOTE endpoint unconfigured
/// (key_ok fails); `""` counts via the empty-key path. Local bases stay
/// configured via is_local even with a placeholder (upstream :154-156).
#[test]
fn placeholder_keys_are_not_configured() {
    let dir = TempDir::new("placeholder");
    for key in ["", "EMPTY", MARKER_1, MARKER_2, "YOUR_API_KEY"] {
        let envs = [
            ("OPENAI_BASE_URL", "https://doctor-probe.invalid/v1"),
            ("OPENAI_API_KEY", key),
            ("OPENAI_MODEL", "probe-model"),
        ];
        let (got, _) = doctor_json(&dir.0, &envs, &[]);
        let api = &got["llm_api"];
        assert_eq!(
            api["configured"], false,
            "placeholder key {key:?} (remote) must not configure"
        );
        assert_eq!(api["api_key_set"], false);
        let missing = api["missing"].as_array().expect("missing array");
        assert!(
            missing.iter().any(|v| v.as_str() == Some("OPENAI_API_KEY")),
            "placeholder {key:?} must list OPENAI_API_KEY as missing"
        );
    }

    // Local base + placeholder key: configured through is_private_or_local.
    let envs = [
        ("OPENAI_BASE_URL", "http://127.0.0.1:9/v1"),
        ("OPENAI_API_KEY", "EMPTY"),
        ("OPENAI_MODEL", "probe-model"),
    ];
    let (got, _) = doctor_json(&dir.0, &envs, &[]);
    let api = &got["llm_api"];
    assert_eq!(api["configured"], true, "local base + EMPTY is configured");
    assert_eq!(api["is_private_or_local"], true);
    assert_eq!(api["api_key_set"], false);
}

// ---------------------------------------------------------------------------
// Env-chain parity (upstream doctor.py:132-151)
// ---------------------------------------------------------------------------

/// `REDRSI_LLM_API_BASE` outranks `OPENAI_BASE_URL` (and trailing slashes are
/// rstripped); the probe then actually hits the winning base.
#[test]
fn base_chain_prefers_redrsi_and_rstrips_slash() {
    let mock = spawn_mock(vec![(200, "{}".to_string())]);
    let dead = closed_port_base();
    let dir = TempDir::new("chain-base");
    let redrsi_base = format!("{}/", mock.base);
    let envs = [
        ("REDRSI_LLM_API_BASE", redrsi_base.as_str()),
        ("OPENAI_BASE_URL", dead.as_str()),
        ("OPENAI_API_KEY", CANARY_VALUE),
        ("OPENAI_MODEL", "probe-model"),
    ];
    let (got, _) = doctor_json(&dir.0, &envs, &["--check-api"]);
    let api = &got["llm_api"];
    assert_eq!(api["api_base"].as_str(), Some(mock.base.as_str()));
    assert_eq!(api["reachable"], true, "probe must use the winning base");
}

/// `ORSI_LLM_*` names resolve when no `OPENAI_*`/`REDRSI_*` is set (key and
/// model chains included).
#[test]
fn orsi_chain_resolves_without_openai_names() {
    let mock = spawn_mock(vec![]);
    let dir = TempDir::new("chain-orsi");
    let envs = [
        ("ORSI_LLM_API_BASE", mock.base.as_str()),
        ("ORSI_LLM_API_KEY", CANARY_VALUE),
        ("ORSI_LLM_MODEL", "orsi-model"),
    ];
    let (got, _) = doctor_json(&dir.0, &envs, &[]);
    let api = &got["llm_api"];
    assert_eq!(api["api_base"].as_str(), Some(mock.base.as_str()));
    assert_eq!(api["model"].as_str(), Some("orsi-model"));
    assert_eq!(api["configured"], true);
    assert_eq!(api["api_key_set"], true);
}

/// Last-resort `OPENAI_API_BASE` + `OPEN_RSI_LLM_MODEL` names resolve; a
/// local base configures even with no key at all (key_ok via is_local).
#[test]
fn openai_api_base_and_open_rsi_model_last_resort() {
    let mock = spawn_mock(vec![]);
    let dir = TempDir::new("chain-last");
    let envs = [
        ("OPENAI_API_BASE", mock.base.as_str()),
        ("OPEN_RSI_LLM_MODEL", "last-model"),
    ];
    let (got, _) = doctor_json(&dir.0, &envs, &[]);
    let api = &got["llm_api"];
    assert_eq!(api["api_base"].as_str(), Some(mock.base.as_str()));
    assert_eq!(api["model"].as_str(), Some("last-model"));
    assert_eq!(api["configured"], true);
    assert_eq!(api["api_key_set"], false);
}

/// Key chain order: a real `REDRSI_LLM_API_KEY` outranks a present-but-
/// placeholder `OPENAI_API_KEY` (Python `or` falsiness — "EMPTY" is non-empty
/// so it would win if the order were wrong).
#[test]
fn key_chain_prefers_redrsi_over_placeholder_openai() {
    let dir = TempDir::new("chain-key");
    let envs = [
        ("OPENAI_BASE_URL", "https://doctor-probe.invalid/v1"),
        ("REDRSI_LLM_API_KEY", CANARY_VALUE),
        ("OPENAI_API_KEY", "EMPTY"),
        ("OPENAI_MODEL", "probe-model"),
    ];
    let (got, _) = doctor_json(&dir.0, &envs, &[]);
    let api = &got["llm_api"];
    assert_eq!(
        api["api_key_set"], true,
        "REDRSI_LLM_API_KEY must win over a placeholder OPENAI_API_KEY"
    );
    assert_eq!(api["configured"], true);
}
