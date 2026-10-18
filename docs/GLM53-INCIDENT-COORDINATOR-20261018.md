# Colibri GLM-5.3 — automatic two-observer incident correlation

October 18, 2026. Read-only availability incident reporting only.
The 321B model remains NOT ADMITTED; owner-bound model failover, dynamic
router changes, power actions and recovery restarts remain disabled.

## What was deployed on x1-370

The glm53_incident_coordinator.py module periodically inspects two
physically separate observations:
- x1-370 Tailnet observer querying 100.83.215.83:18320
- xwing LAN observer querying 192.168.1.79:18320

The cross-node source is copied into a versioned Python library
directory alongside the previously reviewed read-only observer and
availability parser. It is not executed from the moving Git worktree.
Peer reads use verified SSH host keys, noninteractive authentication and
bounded stdout and execution time. Both records must be current (<=180s),
within 90s of each other, and from the expected hosts and network paths.
Missing, contradictory or stale reports become NO_QUORUM, not recovery.

The coordinator maintains a mode-0600 private event journal and atomic
state under /home/scott/.local/state/colibri-glm53-incident/. A file
lock prevents overlapping runs. It writes one entry for each new incident
state and a reminder after 3600 seconds. Identical frequent samples are
deduplicated. A bounded 2MiB event journal rejects unsafe/full storage.
An interruption between journal append and state update may generate an
at-least-once duplicate event on retry; consumers must deduplicate.
Raw per-node observers preserve their independent histories.

Runtime:
  colibri-glm53-incident-coordinator.service (oneshot)
  colibri-glm53-incident-coordinator.timer (every 120s)
  CPUQuota=20%, MemoryMax=128MiB, TasksMax=24, TimeoutStartSec=15s
  NoNewPrivileges=yes, ProtectHome=read-only, ProtectSystem=strict,
  private state directory exclusively writable by the scott user.

Physical first invocation recorded:
  corroboration=JOYNER_UNREACHABLE_BOTH_NETWORK_PATHS
  event_type=transition
  independent_observers=2
  decision=HOLD, inference_admitted=false, failover_authorized=false

Second manual invocation succeeded and updated observation time without
duplicating the same event (one incident journal entry). The timer was
enabled only after both invocations passed. Existing fleet-node-health,
fleet-node-reporter and fleet-exec-relay remained active. No Joyner
restart, model load, route mutation or remote write was performed.

## Tests and remaining gates

18 new coordinator tests exercise two network paths, missing/stale
evidence, clock skew, forged readiness, corrupt state, unsafe journal,
replayed timestamps, size limit, interrupted writes, hourly reminder and
transition deduplication. Existing focused availability, production and
observer suites also pass.

The user systemd journal receives GLM53_INCIDENT messages at transitions
and heartbeat. This is not an external push-notification service:
notification delivery still needs a separately verified channel.

The two nodes share administrative custody. They provide independent
network vantage points, not independent signing authorities. Live
failover requires fresh canonical admission for a compatible worker,
authenticated generation proof, per-user fencing and revocation tests.
x1 LM Studio catalogs are empty, xwing native LM Studio :1234 is
unavailable, and Joyner is unreachable. This does not exclude other
workers, but none is admitted through this investigation.

## Operator inspection and rollback

Inspect:
  systemctl --user status colibri-glm53-incident-coordinator.timer
  systemctl --user status colibri-glm53-incident-coordinator.service
  tail -3 ~/.local/state/colibri-glm53-incident/incidents.jsonl
  cat ~/.local/state/colibri-glm53-incident/state.json
  journalctl --user -u colibri-glm53-incident-coordinator.service --since today

Rollback only this component:
  systemctl --user disable --now colibri-glm53-incident-coordinator.timer
  systemctl --user stop colibri-glm53-incident-coordinator.service
Remove only its two unit files after stop if retiring. Retain journals.
The two independent network observers continue unless separately stopped.

GLM production HOLD pending trusted Joyner recovery, an admitted
compatible fallback, authenticated two-user failover, reference-token
correctness and a 72-hour loaded serving/failure-injection soak.
