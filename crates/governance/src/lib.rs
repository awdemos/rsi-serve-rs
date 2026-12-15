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
//!   authorization subset; AST fences land with Task 2).
//! - [`keys`]: frozen-core patterns + immutable launch keys.

pub mod contracts;
pub mod keys;
pub mod roofline;
pub mod sandbox;

pub use contracts::{
    ActiveClaim, AttemptRecord, CudaExtensionSpec, FileEdit, PatchRequest, now_unix_ts,
    py_json_dumps, sha256_hex,
};
pub use keys::{FROZEN_CORE_PATTERNS, IMMUTABLE_LAUNCH_KEYS, is_immutable_launch_key};
pub use roofline::{
    HARDWARE_SPECS, HwSpec, RooflineBounds, RooflineInput, compute_roofline_bounds,
};
pub use sandbox::{
    AclViolation, Role, RoleAcl, fn_match, glob_matches, is_foreign_or_unused_file, role_acl,
    role_write_acls, verify_write_acl,
};
