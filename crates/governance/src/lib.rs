//! governance — zero-trust contracts, roofline bounds, and role write-ACLs.
//!
//! Port of upstream `redrsi_serve/governance/` (the package facade re-exports
//! land here, per `docs/PORT_MAP.md`):
//!
//! - [`contracts`]: `FileEdit` / `PatchRequest` / `CudaExtensionSpec` /
//!   `ActiveClaim` / `AttemptRecord` as typed serde structs (snake_case
//!   preserved), with upstream's `normalized_fingerprint` (sha256 of the
//!   sorted-key JSON payload, first 16 hex).
//! - [`roofline`]: heterogeneous accelerator Speed-of-Light bounds.
//! - [`sandbox`]: role write-ACLs, frozen-core lock, immutable launch keys,
//!   foreign/unused file exclusion (upstream `verify_role_write_acl_and_hygiene`
//!   authorization subset; the AST symbol-fence machinery lives in
//!   [`ast_digest`]).
//! - [`keys`]: frozen-core patterns + immutable launch keys.
//! - [`ast_digest`]: tree-sitter AST digests — engine option catalogs,
//!   target digest, quant-factory branches, and sandbox symbol fences.

pub mod ast_digest;
pub mod contracts;
pub mod keys;
pub mod roofline;
pub mod sandbox;

pub use ast_digest::{
    FactoryBranch, FactoryImport, FenceViolation, MacroLeverDecl, SymbolFence, SymbolKind,
    TargetDigest, build_target_digest, check_symbol_fence, extract_engine_options,
    extract_quant_factory_branches, extract_symbol_fences, stage_allowed_ns,
};
pub use contracts::{
    ActiveClaim, AttemptRecord, CudaExtensionSpec, FileEdit, PatchRequest, now_unix_ts,
    py_json_dumps, sha256_hex,
};
pub use keys::{FROZEN_CORE_PATTERNS, IMMUTABLE_LAUNCH_KEYS, is_immutable_launch_key};
pub use roofline::{
    HARDWARE_SPECS, HwSpec, RooflineBounds, RooflineInput, compute_roofline_bounds,
};
pub use sandbox::{
    AclViolation, Role, RoleAcl, check_engine_internal_fence, fn_match, glob_matches,
    is_foreign_or_unused_file, role_acl, role_write_acls, verify_write_acl,
};
