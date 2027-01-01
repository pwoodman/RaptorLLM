# Naming policy

The product and desktop executable are **RaptorLLM**. The command line and
server executables are `raptor-cli` and `raptor-server`. The desktop host
package is `raptor-app`, the server package is `raptor-server`, and internal
packages use the `raptor-` prefix.

Configuration uses `RAPTOR_`. Administrative API routes use `/v1/raptor/`.
Conversations and attachments use `.raptor-chats` and `.raptor-attachments`
under the models directory. Backup files use `.raptorllm-backup`; Drive uses
the existing `.raptor-drive`.

## Upgrading clients and profiles

Point clients at `/v1/raptor/` for administration. Use `x-raptor-tier` to
select the fleet and read the `raptor` object on each `/v1/models` entry.
Set `RAPTOR_API_KEY` or pass `--api-key` before exposing an authenticated
service. Choose the base library with `RAPTOR_MODELS_DIR` or `--models-dir`.
The server does not rename files on startup. See the
[backup and recovery instructions](DESKTOP.md#files-and-compatibility).

## Checks

The [workspace check](../ci/naming_gate.sh) verifies that all local packages
and internal dependencies use the `raptor-` prefix and resolve inside the
source tree. The [Windows smoke test](../ci/smoke_windows.py) verifies
program identities, API authentication, history persistence and rollback.
The [model test](../scripts/validate_windows.py) checks the public metadata
fields. See the [license](../LICENSE) for the copyright and permission notice.
