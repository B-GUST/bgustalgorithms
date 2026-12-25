# `bgustalgorithms`

[![Crates.io](https://img.shields.io/crates/v/bgustalgorithms.svg)](https://crates.io/crates/bgustalgorithms) [![Docs.rs](https://docs.rs/bgustalgorithms/badge.svg)](https://docs.rs/bgustalgorithms) [![License](https://img.shields.io/badge/license-AGPL--3.0%20%7C%20Commercial-orange.svg)](./LICENSE) [![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org) [![GitHub](https://img.shields.io/badge/github-B--GUST%2Fbgustalgorithms-181717.svg)](https://github.com/B-GUST/bgustalgorithms) [![Docs](https://img.shields.io/badge/docs-mdBook-blue.svg)](https://bgustops.com/docs)

**Reusable Statistical, Optimization, and Data-Parallel Rust Algorithm Forge Microservice (`Axum` + `Rayon` + `SurrealDB`).**

---

## Features

- **Parallel Compute (`Rayon`)** — Multi-core data-parallel execution of numerical, scoring, and optimization routines in safe Rust.
- **Persistent Algorithm Registry** — Stores configurations and benchmarked runs in SurrealDB with OpenAPI documentation (`utoipa`).
- **Secured API Surface** — Built on `bgust-common` JWT middleware and CORS controls.

## Installation & Quickstart

```bash
cargo install bgustalgorithms
bgustalgorithms
```

## Attributions & Credits

- [`rayon`](https://github.com/rayon-rs/rayon) (MIT / Apache-2.0) — Data-parallelism library for Rust
- [`axum`](https://github.com/tokio-rs/axum), [`surrealdb`](https://github.com/surrealdb/surrealdb), [`utoipa`](https://github.com/juhaku/utoipa), [`bgust-common`](https://github.com/B-GUST/bgust-common)

---

## Contributing

Contributions from the open-source community are warmly welcome!

1. Fork this repository and create a branch (`git checkout -b feat/your-improvement`).
2. Run formatting, linting, and tests before opening a PR:
   ```bash
   cargo fmt --check
   CARGO_BUILD_JOBS=2 cargo clippy -j 2 --all-targets
   CARGO_BUILD_JOBS=2 cargo test -j 2
   ```
3. Follow the guidelines in [`CONTRIBUTING.md`](./CONTRIBUTING.md) and never commit `.env` files, credentials, or binary model weights.
4. Open a Pull Request describing **why** the change matters, **what** changed, and **how** it was tested.

---

## License

Dual-licensed under **AGPL-3.0-only** ([`LICENSE`](./LICENSE)) and the optional **B-GUST Commercial License** ([`COMMERCIAL_LICENSE.md`](./COMMERCIAL_LICENSE.md)).
