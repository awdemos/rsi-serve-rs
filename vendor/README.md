# vendor/ — air-gap offline builds (M4 T23)

All crate dependencies are vendored here so the whole workspace builds
with no network and no registry (design spec:27, "air-gap friendly").
The manifest lock was NOT modified to produce this tree (Cargo.lock
unchanged; the flate2 add predates it as the approved manifest exception
`21cb8c6`, M3).

## Building offline

One-shot, no local config changes:

    cargo build --release --offline --config vendor/config-snippet.toml

(or the equivalent `cargo test` / `cargo clippy` invocation). The snippet
redirects `crates-io` to this directory.

Alternatively, append the snippet to your `.cargo/config.toml` once per
machine; note that file is provisioner-managed on awdemos hosts
(`cargo-target-provision` writes the `[build] target-dir` block and
leaves marked files untouched, so appending below the marker is safe).

## Regenerating

    cargo vendor vendor/ > vendor/config-snippet.toml

Keep `Cargo.lock` committed and unchanged; vendor output is a pure
function of it. Verified 2026-12-18: 231 crates, full gate
(`./scripts/check.sh`) green under `CARGO_NET_OFFLINE=true` (1304 tests).