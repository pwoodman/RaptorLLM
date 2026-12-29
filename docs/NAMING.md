# Naming policy

The product and desktop executable are **RaptorLLM**. The command line and
server executables are `raptor-cli` and `raptor-server`. The desktop host
package is `raptor-app`, the server package is `raptor-server`, and internal
packages use the `raptor-` prefix.

Configuration uses `RAPTOR_`; administrative API routes use `/v1/raptor/`.
Conversations and attachments use `.raptor-chats` and `.raptor-attachments`
under the models directory. Backup files use `.raptorllm-backup`; Drive uses
the existing `.raptor-drive`.

## Compatibility and attribution

The 2.0 release retains legacy route and environment aliases and migrates old
profile paths without deleting or overwriting user data. The compatibility
implementation and its tests are narrowly isolated so they can be removed in
2.1 only after an explicit data-access review. If old and new locations both
exist, neither is overwritten.

Copyright and license notices must remain intact. Attribution belongs in
`CREDITS.md`, the license, generated third-party notices and the native About
and Credits dialog. Historical measurements must not be presented as new
results after renaming.

## Naming gate

The exact command and exclusions are maintained in
[`ci/naming_gate.sh`](../ci/naming_gate.sh). It searches tracked content
case-insensitively. Exclusions cover attribution, this policy, the gate,
the isolated compatibility module, the About dialog and exactly two immutable
archived benchmark reports. The reports retain original measurement
provenance rather than being rewritten. These exceptions do not cover entire
crates or general documentation. The untracked execution plan is outside the
search. Review compatibility and data access before removing its exception.

The historical exceptions are exactly
[`drive/models/muse-glimmer-1-5-30b/1.0.0/runs.jsonl`](../drive/models/muse-glimmer-1-5-30b/1.0.0/runs.jsonl)
and [`drive/models/qwen4-35b-a3b/1.0.0/runs.jsonl`](../drive/models/qwen4-35b-a3b/1.0.0/runs.jsonl).
Their recorded hardware output contains the original configuration spelling.
Changing those records would alter the provenance of the measurements.
