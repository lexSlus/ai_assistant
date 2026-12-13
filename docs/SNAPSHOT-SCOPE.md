# Public snapshot scope

Prepared on 2026-12-13 from the backend source tree and its existing Tauri frontend.
Application Python, TypeScript and Rust source files are copied without behavioral changes.
Dependency lock files, migrations, required UI assets and technical tests are included.
Public configuration examples and this documentation are prepared for a standalone checkout.

Omitted: real .env files; private document corpus; conversation history; checkpoints and
database backups; provider traces and usage dumps; acceptance answers and reports containing
source excerpts; one-off corpus-specific probes and migrations from older projects; Ragas
datasets tied to the private corpus; node_modules; Python environments; target/dist builds;
installers; caches; editor state; obsolete client backup copies and legacy deployment files.

The retained ops helpers cover normal ingestion, service management, role provisioning,
observability provisioning and backup/restore inspection. Corpus-dependent experiments
remain local. The public repository is a code snapshot, not a backup of the running system.

No license is assigned by this snapshot. Dependency and asset licenses remain applicable.
Publishing source does not change the disabled status or acceptance status of experimental
workflows. Do not confuse a successful repository upload with deployment or quality approval.
