//! Zero-trust role write-ACLs — a port of the pre-dispatch write fence from
//! upstream `redrsi_serve/governance/sandbox.py`.
//!
//! Upstream's `verify_role_write_acl_and_hygiene` bundles the path fence with
//! CLI-schema checks, AST symbol fences, and apply-stage hygiene (those land
//! with Task 2's `ast_digest` and Task 3's scheduler). This module ports the
//! *authorization* core 1:1:
//!
//! - [`ROLE_WRITE_ACLS`]: per-role label, native-extension permission, CLI
//!   key regex (kept as the upstream Python regex source for later tasks),
//!   and the allowed-file glob fence.
//! - [`verify_write_acl`]: reject unknown roles, illegal/empty paths, frozen
//!   core patterns, foreign/unused vendor files, out-of-scope files, and
//!   immutable launch keys (merged across all launch-update maps) — before
//!   any dispatch, with a reason string.
//!
//! Glob semantics mirror upstream `fnmatch` + `_glob_matches` (case-sensitive
//! on this POSIX target; `*` spans path separators; `**/` prefixes also match
//! with the prefix collapsed or at the root). Character classes `[...]` are
//! not implemented — a guard test asserts no ported pattern uses them.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::contracts::PatchRequest;
use crate::keys::{FROZEN_CORE_PATTERNS, is_immutable_launch_key};

/// Specialist agent roles (upstream `ROLE_WRITE_ACLS` keys). Declaration
/// order matches upstream's dict order; `Ord` follows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Schedule,
    PdKvTransport,
    SpecGraph,
    CommCompile,
    ModelLayer,
    KernelAttn,
    KernelMoe,
    KernelNorm,
    GlobalCoordinator,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Schedule => "schedule",
            Role::PdKvTransport => "pd_kv_transport",
            Role::SpecGraph => "spec_graph",
            Role::CommCompile => "comm_compile",
            Role::ModelLayer => "model_layer",
            Role::KernelAttn => "kernel_attn",
            Role::KernelMoe => "kernel_moe",
            Role::KernelNorm => "kernel_norm",
            Role::GlobalCoordinator => "global_coordinator",
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Role {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "schedule" => Ok(Role::Schedule),
            "pd_kv_transport" => Ok(Role::PdKvTransport),
            "spec_graph" => Ok(Role::SpecGraph),
            "comm_compile" => Ok(Role::CommCompile),
            "model_layer" => Ok(Role::ModelLayer),
            "kernel_attn" => Ok(Role::KernelAttn),
            "kernel_moe" => Ok(Role::KernelMoe),
            "kernel_norm" => Ok(Role::KernelNorm),
            "global_coordinator" => Ok(Role::GlobalCoordinator),
            _ => Err(()),
        }
    }
}

/// One role's write fence (upstream `ROLE_WRITE_ACLS[role]` entry).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoleAcl {
    /// Human label (upstream, kept verbatim incl. Chinese).
    pub label: &'static str,
    /// Whether the role may submit native C++/CUDA/Ascend extensions.
    pub allow_cuda_ext: bool,
    /// Upstream Python regex source for CLI launch keys this role may touch
    /// (consumed by later milestones' schema checks; not compiled here).
    pub cli_key_regex: &'static str,
    /// fnmatch globs of files this role may edit (relative to engine root).
    pub allowed_file_globs: &'static [&'static str],
}

static ROLE_WRITE_ACLS: OnceLock<BTreeMap<Role, RoleAcl>> = OnceLock::new();

fn build_role_write_acls() -> BTreeMap<Role, RoleAcl> {
    let mut m = BTreeMap::new();
    m.insert(
        Role::Schedule,
        RoleAcl {
            label: "批处理流控、分块 Prefill 与 KV/Radix 状态池专家",
            allow_cuda_ext: false,
            cli_key_regex: "(prefill|chunk|max_running|max_queued|max_num_seqs|max_num_batched|conservativeness|delayer|priority|recv_interval|free_slots|radix|prefix_caching|async_sched|padding|speculative|swa_full|swa_bounded|mamba_track|stream_interval|schedule|scheduler_steps|continuous_decode|mixed_chunk|single_batch_overlap|two_batch_overlap|sampling_backend|cudagraph_gc|num_lookahead|draft)",
            allowed_file_globs: &[
                "*managers/*sched*.py",
                "*/managers/*sched*.py",
                "**/managers/*sched*.py",
                "**/managers/*batch*.py",
                "**/mem_cache/**/*.py",
                "**/mem_cache/*.py",
                "**/speculative/*.py",
                "**/spec_decode/*.py",
                "**/core/sched/**/*.py",
                "**/core/sched/*.py",
                "**/v1/core/**/*.py",
                "**/worker/*step*.py",
            ],
        },
    );
    m.insert(
        Role::PdKvTransport,
        RoleAcl {
            label: "PD 分离传输、Mooncake/RDMA 与请求流水线专家",
            allow_cuda_ext: true,
            cli_key_regex: "(transfer|mooncake|nixl|disagg|bootstrap|ipc|zmq|stream_interval|overlap|async_sched)",
            allowed_file_globs: &[
                "**/disaggregation/**/*.py",
                "**/disaggregation/*.py",
                "**/distributed/kv_transfer/**/*.py",
                "**/connector/**/*.py",
                "**/managers/io_struct*.py",
                "**/managers/multi_tokenizer*.py",
                "**/managers/template*.py",
            ],
        },
    );
    m.insert(
        Role::SpecGraph,
        RoleAcl {
            label: "投机采样 MTP/EAGLE/DFLY 与静态图捕获/编译专家",
            allow_cuda_ext: true,
            cli_key_regex: "(speculative|draft|num_lookahead|ngram|eagle|mtp|dfly|dspark|graph|cudagraph|aclgraph|npugraph|compile|compilation_config|additional_config|inductor|piecewise|padding)",
            allowed_file_globs: &[
                "**/speculative/**/*.py",
                "**/speculative/*.py",
                "**/spec_decode/**/*.py",
                "**/spec_decode/*.py",
                "**/compilation/**/*.py",
                "**/compilation/*.py",
                "**/model_executor/*graph*.py",
                "**/model_executor/model_runner_components/*.py",
                "**/model_executor/piecewise*.py",
                "**/*graph_runner*.py",
                "**/*cudagraph*.py",
                "**/*aclgraph*.py",
                "**/*npugraph*.py",
            ],
        },
    );
    m.insert(
        Role::CommCompile,
        RoleAcl {
            label: "分布式通信、TP/EP/DP 与对称多播融合专家",
            allow_cuda_ext: true,
            cli_key_regex: "(^tp_size$|tensor_parallel|^pp_size$|pipeline_parallel|^ep$|^ep_size$|expert_parallel|^dp_size$|data_parallel|dp_attention|attn_dp|dp_lm_head|local_control_broadcast|custom_all_reduce|disaggregation_mode|all_reduce|allreduce|nccl|hccl|rccl|nvls|symm_mem|compile|graph|mem_fraction|gpu_memory_utilization|npu_memory|a2a|deepep|overlap|multistream|mc2|flashcomm|additional_config|engram_config)",
            allowed_file_globs: &[
                "**/distributed/*.py",
                "**/distributed/**/*.py",
                "**/layers/communication/*.py",
                "**/layers/communication/**/*.py",
                "**/layers/communicator*.py",
                "**/kernels/ops/communication/*.py",
                "**/kernels/ops/communication/**/*.py",
                "**/compilation/*.py",
                "**/compilation/**/*.py",
                "**/*comm_fusion*.py",
                "**/*all_reduce*.py",
                "**/*a2a*.py",
                "**/*deepep*.py",
                "**/*graph_runner*.py",
                "**/*cudagraph*.py",
                "**/*aclgraph*.py",
                "**/*npugraph*.py",
            ],
        },
    );
    m.insert(
        Role::ModelLayer,
        RoleAcl {
            label: "模型主干组装、跨层元数据复用与采样层专家",
            allow_cuda_ext: true,
            cli_key_regex: "(backend|gemm|attention|moe|mamba|topk|logits|sampler|speculative|triton|flashinfer|cutlass|deepgemm|acl|ascend)",
            allowed_file_globs: &[
                "**/models/*.py",
                "**/models/**/*.py",
                "**/speculative/*.py",
                "**/spec_decode/*.py",
                "**/layers/sampler*.py",
                "**/sample/*.py",
                "**/v1/sample/*.py",
                "**/layers/logits_processor*.py",
                "**/layers/vocab_parallel*.py",
                "**/model_executor/forward_batch*.py",
                "**/model_executor/*model_runner*.py",
                "**/worker/*model_runner*.py",
            ],
        },
    );
    m.insert(
        Role::KernelAttn,
        RoleAcl {
            label: "Attention / MLA / 稀疏 DSA / 线性 KDA 与 RoPE 算子专家",
            allow_cuda_ext: true,
            cli_key_regex: "(attention_backend|decode_attention_backend|prefill_attention_backend|linear_attn|mamba_backend|dsa_|nsa_|qsa_|sampling_backend)",
            allowed_file_globs: &[
                "**/kernels/ops/attention/**/*.py",
                "**/kernels/ops/attention/*.py",
                "**/layers/attention/**/*.py",
                "**/layers/attention/*.py",
                "**/layers/mamba/**/*.py",
                "**/layers/mamba/*.py",
                "**/attention/**/*.py",
                "**/attention/*.py",
                "**/ops/*attn*.py",
                "**/ops/*mla*.py",
                "**/ops/*kda*.py",
                "**/ops/*fla*.py",
                "**/ops/*rotary*.py",
                "**/*rotary_embedding*.py",
            ],
        },
    );
    m.insert(
        Role::KernelMoe,
        RoleAcl {
            label: "MoE 门控路由、分组 GEMM 与 FP4/FP8/INT4 矩阵算子专家",
            allow_cuda_ext: true,
            cli_key_regex: "(moe_runner_backend|moe_a2a_backend|bf16_gemm_backend|fp8_gemm_backend|ep_num_redundant|deep_gemm|humming|marlin)",
            allowed_file_globs: &[
                "**/kernels/ops/moe/**/*.py",
                "**/kernels/ops/moe/*.py",
                "**/kernels/ops/gemm/**/*.py",
                "**/kernels/ops/gemm/*.py",
                "**/layers/moe/**/*.py",
                "**/layers/moe/*.py",
                "**/fused_moe/**/*.py",
                "**/fused_moe/*.py",
                "**/layers/linear*.py",
                "**/layers/quantization/compressed_tensors/**/*.py",
                "**/layers/quantization/*moe*.py",
                "**/layers/quantization/*fp4*.py",
                "**/layers/quantization/*fp8*.py",
                "**/ops/*moe*.py",
                "**/ops/*topk*.py",
                "**/ops/*gemm*.py",
            ],
        },
    );
    m.insert(
        Role::KernelNorm,
        RoleAcl {
            label: "Norm / 激活 / 残差连接融合与访存压榨专家",
            allow_cuda_ext: true,
            cli_key_regex: "$^",
            allowed_file_globs: &[
                "**/kernels/ops/layernorm/**/*.py",
                "**/kernels/ops/layernorm/*.py",
                "**/kernels/ops/elementwise/**/*.py",
                "**/kernels/ops/elementwise/*.py",
                "**/kernels/ops/embeddings/**/*.py",
                "**/kernels/ops/embeddings/*.py",
                "**/kernels/ops/*/*.py",
                "**/layers/layernorm*.py",
                "**/layers/activation*.py",
                "**/layers/quantization/**/*.py",
                "**/layers/quantization/*.py",
                "**/layers/*hc*.py",
                "**/layers/*hyperconnection*.py",
                "**/layers/*engram*.py",
                "**/ops/*norm*.py",
                "**/ops/*act*.py",
            ],
        },
    );
    m.insert(
        Role::GlobalCoordinator,
        RoleAcl {
            label: "全局跨层保底与动态集群调度总控专家",
            allow_cuda_ext: true,
            cli_key_regex: ".+",
            allowed_file_globs: &["**/*.py", "*.py"],
        },
    );
    m
}

/// The full role write-ACL table (upstream `ROLE_WRITE_ACLS`).
pub fn role_write_acls() -> &'static BTreeMap<Role, RoleAcl> {
    ROLE_WRITE_ACLS.get_or_init(build_role_write_acls)
}

/// Look up one role's ACL by wire name; `None` for unknown roles.
pub fn role_acl(role: &str) -> Option<&'static RoleAcl> {
    role.parse::<Role>()
        .ok()
        .and_then(|r| role_write_acls().get(&r))
}

/// Why a write was rejected. Carries context (role, path, key name) but never
/// secret values (M0 redaction rule).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AclViolation {
    /// Role is not one of the nine specialists.
    UnknownRole(String),
    /// Empty path or `..` traversal component.
    IllegalPath(String),
    /// Path matches a frozen-core fnmatch pattern (relative or basename).
    FrozenCore { path: String, pattern: &'static str },
    /// File belongs to a foreign accelerator vendor or an unused
    /// multimodal encoder (language-only RSI scope).
    ForeignUnused { path: String },
    /// Path is outside the role's glob fence.
    OutsideRoleScope { role: String, path: String },
    /// Launch key is in `IMMUTABLE_LAUNCH_KEYS`.
    ImmutableLaunchKey(String),
    /// Native C++/CUDA extension submitted by a role whose ACL bars
    /// `allow_cuda_ext` (sec-hardening: the field was declared but inert).
    CudaExtNotAllowed { role: String, ext_name: String },
    /// Engine-Internal Optimization Mode rejected external CLI launch / env
    /// overrides (upstream `verify_role_write_acl_and_hygiene`,
    /// `governance/sandbox.py:623-631`).
    EngineInternalMode,
}

/// Byte-exact upstream reject reason for [`AclViolation::EngineInternalMode`]
/// (`governance/sandbox.py:626-630`, string-literal concatenation joined).
const ENGINE_INTERNAL_MODE_REASON: &str = "Engine-Internal Optimization Mode is active (`--engine-internal-only`): external CLI `launch_overrides` and `env_overrides` MUST remain empty `{}`! Implement optimizations directly inside the inference engine source/Triton/CUDA/Ascend kernels (`search_replace_blocks` / `edits` / `cuda_extension`) so the patched engine works out-of-the-box with zero external flag changes.";

impl fmt::Display for AclViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AclViolation::UnknownRole(role) => {
                let mut valid: Vec<&str> = role_write_acls().keys().map(|r| r.as_str()).collect();
                valid.sort_unstable();
                write!(
                    f,
                    "Unknown agent role: {role:?} (valid roles: {})",
                    valid.join(", ")
                )
            }
            AclViolation::IllegalPath(path) => {
                write!(f, "illegal or empty file_path {path:?}")
            }
            AclViolation::FrozenCore { path, pattern } => {
                write!(
                    f,
                    "security violation — {path} matches frozen core pattern {pattern}"
                )
            }
            AclViolation::ForeignUnused { path } => write!(
                f,
                "file {path} belongs to a foreign accelerator vendor or an unused \
                 multimodal encoder — excluded from write scope"
            ),
            AclViolation::OutsideRoleScope { role, path } => {
                let globs = role_acl(role)
                    .map(|acl| acl.allowed_file_globs.join(", "))
                    .unwrap_or_default();
                write!(
                    f,
                    "role {role:?} write-fence blocked {path:?} (allowed globs: {globs})"
                )
            }
            AclViolation::ImmutableLaunchKey(key) => write!(
                f,
                "Launch key {key:?} is strictly immutable (lossless deployment \
                 contract lock)"
            ),
            AclViolation::CudaExtNotAllowed { role, ext_name } => write!(
                f,
                "role {role:?} write-fence blocked native extension {ext_name:?} \
                 (allow_cuda_ext = false for this role; drop `cuda_extension` \
                 and propose a Python-level change)"
            ),
            AclViolation::EngineInternalMode => {
                write!(f, "{ENGINE_INTERNAL_MODE_REASON}")
            }
        }
    }
}

impl std::error::Error for AclViolation {}

/// Engine-Internal Optimization Mode fence (upstream
/// `verify_role_write_acl_and_hygiene`, `governance/sandbox.py:623-631`):
/// when `engine_internal_only` is set and this is not the initial `startup`
/// patch, any external CLI launch override (any of the three launch maps)
/// or env override is rejected — optimizations must live in engine source
/// (`edits` / `cuda_extension`), which stay allowed.
///
/// Single enforcement seam mirroring [`check_cuda_ext_permission`]: the
/// dispatch gate (scheduler CPU precheck) and the team workflow preflight
/// both call this so the two layers can never disagree.
///
/// HARDENED vs upstream: upstream gates on `merged_launch_checks or
/// req.env_updates` truthiness of the *merged* dict; the Rust port checks
/// the three maps directly (same semantics — a merged dict is non-empty
/// iff any source map is). Upstream also threads `startup` through; kept
/// here so the initial controller patch is exempt, per `sandbox.py:623`.
pub fn check_engine_internal_fence(
    engine_internal_only: bool,
    startup: bool,
    patch: &PatchRequest,
) -> Result<(), AclViolation> {
    if !engine_internal_only || startup {
        return Ok(());
    }
    let launch_any = !patch.launch_updates.is_empty()
        || !patch.prefill_launch_updates.is_empty()
        || !patch.decode_launch_updates.is_empty();
    if launch_any || !patch.env_updates.is_empty() {
        return Err(AclViolation::EngineInternalMode);
    }
    Ok(())
}

/// Enforce the role ACL's `allow_cuda_ext` fence (adversarial-review fix,
/// 2026-12-17 HIGH-1): the field existed per role in `ROLE_WRITE_ACLS` but
/// no code read it, so any role could submit arbitrary C++/CUDA source for
/// the serving engine to compile into a loadable `.so`. This is the single
/// enforcement seam — called by the scheduler CPU precheck (dispatch gate)
/// and the team workflow `validate_candidate` (preflight gate) — so the two
/// layers can never disagree.
///
/// Fail-closed: a request carrying `cuda_extension` under an unknown role
/// yields [`AclViolation::UnknownRole`]. Requests without an extension are
/// always `Ok` (role validity itself is fenced by [`verify_write_acl`] and
/// the precheck's role parse).
pub fn check_cuda_ext_permission(role: &str, patch: &PatchRequest) -> Result<(), AclViolation> {
    if patch.cuda_extension.is_none() {
        return Ok(());
    }
    let parsed = role
        .parse::<Role>()
        .map_err(|_| AclViolation::UnknownRole(role.to_string()))?;
    let acl = &role_write_acls()[&parsed];
    if !acl.allow_cuda_ext {
        return Err(AclViolation::CudaExtNotAllowed {
            role: role.to_string(),
            ext_name: patch
                .cuda_extension
                .as_ref()
                .map(|c| c.ext_name.clone())
                .unwrap_or_default(),
        });
    }
    Ok(())
}

/// Python `fnmatch.fnmatch` semantics on POSIX (case-sensitive): `*` matches
/// any run of chars *including* `/`, `?` matches one char. Character classes
/// are not supported (ported patterns never use them — guarded by a test).
pub fn fn_match(text: &str, pattern: &str) -> bool {
    let t: Vec<char> = text.chars().collect();
    let p: Vec<char> = pattern.chars().collect();
    let (mut ti, mut pi) = (0usize, 0usize);
    // Backtrack point: (text index when last `*` was seen, pattern index after it).
    let mut star: Option<(usize, usize)> = None;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            ti += 1;
            pi += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some((ti, pi));
            pi += 1;
        } else if let Some((s_ti, s_pi)) = star {
            // `*` swallows one more char and we retry from after it.
            ti = s_ti + 1;
            star = Some((ti, s_pi));
            pi = s_pi + 1;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn basename(rel: &str) -> &str {
    rel.rsplit('/').next().unwrap_or(rel)
}

/// Upstream `_glob_matches`: plain fnmatch first; then `**/`-aware fallbacks
/// (prefix collapsed, `*/`-prefixed, literal-prefix split, basename for
/// extension-only suffixes).
pub fn glob_matches(rel_path: &str, pattern: &str) -> bool {
    let rel = rel_path.trim().trim_start_matches('/');
    if fn_match(rel, pattern) {
        return true;
    }
    if pattern.contains("**/") {
        let collapsed = pattern.replace("**/", "");
        if fn_match(rel, &collapsed) || fn_match(rel, &format!("*/{collapsed}")) {
            return true;
        }
        if let Some((prefix, suffix)) = pattern.split_once("**/")
            && (prefix.is_empty() || rel.starts_with(prefix))
        {
            let rest = &rel[prefix.len()..];
            if fn_match(rest, suffix)
                || fn_match(rest, &format!("*/{suffix}"))
                || (!suffix.contains('/') && fn_match(basename(rel), suffix))
            {
                return true;
            }
        }
    }
    false
}

/// Upstream `_FOREIGN_VENDOR_TOKENS` + unused-multimodal check.
pub fn is_foreign_or_unused_file(rel_path: &str, vendor: &str, language_only: bool) -> bool {
    const FOREIGN_VENDOR_TOKENS: &[(&str, &[&str])] = &[
        (
            "nvidia",
            &[
                "rocm",
                "_hip",
                "aiter",
                "npu",
                "ascend",
                "mindie",
                "modelslim",
                "xpu",
                "musa",
            ],
        ),
        (
            "ascend",
            &[
                "rocm",
                "_hip",
                "aiter",
                "trtllm",
                "flashinfer",
                "cutlass",
                "xpu",
                "musa",
            ],
        ),
        (
            "rocm",
            &[
                "npu",
                "ascend",
                "mindie",
                "modelslim",
                "trtllm",
                "xpu",
                "musa",
            ],
        ),
    ];
    let low = rel_path.to_lowercase().replace('\\', "/");
    let v = vendor.to_lowercase().trim().to_string();
    for (vk, bad) in FOREIGN_VENDOR_TOKENS {
        if *vk == v && bad.iter().any(|b| low.contains(b)) {
            return true;
        }
    }
    language_only
        && ["_vl.py", "/vision", "vision_", "mm_schedule"]
            .iter()
            .any(|t| low.contains(t))
}

/// First frozen-core pattern matching `rel` (relative path or basename), in
/// upstream tuple order.
fn frozen_core_match(rel: &str) -> Option<&'static str> {
    let name = basename(rel);
    FROZEN_CORE_PATTERNS
        .iter()
        .copied()
        .find(|p| fn_match(rel, p) || fn_match(name, p))
}

/// Zero-trust write check for one candidate edit, evaluated pre-dispatch
/// (upstream `verify_role_write_acl_and_hygiene`, authorization subset).
///
/// Checks, in order: unknown role → illegal/empty path → frozen core →
/// foreign/unused file → role glob fence → immutable launch keys (merged
/// across `launch_updates`, `prefill_launch_updates`,
/// `decode_launch_updates`; sorted for a deterministic first offender).
///
/// `patch` supplies the launch-surface context; `role` is the authoritative
/// role (callers pass `patch.role`). Engine-directory existence checks and
/// AST hygiene gates are intentionally out of scope for this task.
pub fn verify_write_acl(
    role: &str,
    rel_path: &str,
    patch: &PatchRequest,
) -> Result<(), AclViolation> {
    let role = role
        .parse::<Role>()
        .map_err(|_| AclViolation::UnknownRole(role.to_string()))?;
    let acl = &role_write_acls()[&role];

    let rel = rel_path.trim().trim_start_matches('/');
    if rel.is_empty() || rel.split('/').any(|part| part == "..") {
        return Err(AclViolation::IllegalPath(rel_path.to_string()));
    }
    if let Some(pattern) = frozen_core_match(rel) {
        return Err(AclViolation::FrozenCore {
            path: rel.to_string(),
            pattern,
        });
    }
    if is_foreign_or_unused_file(rel, "", true) {
        return Err(AclViolation::ForeignUnused {
            path: rel.to_string(),
        });
    }
    if !acl.allowed_file_globs.iter().any(|g| glob_matches(rel, g)) {
        return Err(AclViolation::OutsideRoleScope {
            role: role.to_string(),
            path: rel.to_string(),
        });
    }

    let mut keys: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for map in [
        &patch.launch_updates,
        &patch.prefill_launch_updates,
        &patch.decode_launch_updates,
    ] {
        keys.extend(map.keys().map(String::as_str));
    }
    if let Some(key) = keys.into_iter().find(|k| is_immutable_launch_key(k)) {
        return Err(AclViolation::ImmutableLaunchKey(key.to_string()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fn_match_basics() {
        assert!(fn_match("scheduler.py", "*sched*.py"));
        assert!(fn_match("a/b/sched.py", "*sched*.py")); // * spans /
        assert!(fn_match("axb", "a?b")); // ? single char
        assert!(fn_match("a/b/sched.py", "?/b/sched.py"));
        assert!(!fn_match("a/b/sched.py", "a?/sched.py")); // ? eats the '/', then '/' vs 'b' fails
        assert!(!fn_match("a/b/sched.py", "a/sched.py"));
        assert!(!fn_match("scheduler.py.bak", "*sched*.py")); // anchored at end
        assert!(fn_match("http_server.py", "*http_server.py"));
        assert!(!fn_match("metrics.json", "*metrics*.py"));
        assert!(fn_match("my_metrics_utils.py", "*metrics*.py"));
    }

    #[test]
    fn glob_matches_doublestar_fallbacks() {
        // Direct fnmatch hit.
        assert!(glob_matches(
            "python/sglang/srt/managers/scheduler.py",
            "**/managers/*sched*.py"
        ));
        // Prefix collapsed: no leading directories.
        assert!(glob_matches(
            "managers/scheduler.py",
            "**/managers/*sched*.py"
        ));
        // `*/`-prefixed collapse.
        assert!(glob_matches("x/managers/sched.py", "**/managers/*.py"));
        // Literal prefix split.
        assert!(glob_matches(
            "srt/managers/sched.py",
            "srt/**/managers/*.py"
        ));
        assert!(!glob_matches(
            "other/managers/sched.py",
            "srt/**/managers/*.py"
        ));
        // Basename fallback for extension-only suffix.
        assert!(glob_matches(
            "deep/a/b/cudagraph_runner.py",
            "**/deep/**/*cudagraph*.py"
        ));
        // Misses stay misses.
        assert!(!glob_matches(
            "srt/layers/attention/fla.py",
            "**/managers/*sched*.py"
        ));
        assert!(!glob_matches("ops/foo.py", "**/ops/*/*.py"));
        assert!(glob_matches("ops/attention/foo.py", "**/ops/*/*.py"));
    }

    #[test]
    fn frozen_core_match_uses_basename_too() {
        assert_eq!(
            frozen_core_match("srt/http_server.py"),
            Some("*http_server.py")
        );
        assert_eq!(frozen_core_match("deep/dir/auth_mod.py"), Some("*auth*.py"));
        assert_eq!(frozen_core_match("srt/managers/scheduler.py"), None);
    }
}
