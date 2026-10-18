# GLM-5.3: out-of-band continuous availability incident observer

October 18, 2026. **READ-ONLY telemetry only**; GLM serving,
automatic route admission, credential renewal, and power operations remain
disabled. This x1-370 observer records remote outages independently of Joyner.

## Confirmed incident: independent Tailnet and LAN witnesses

- On x1-370, Joyner Tailscale 100.83.215.83 is offline, last seen ~1h ago;
  SSH and HTTP model service GET timed out.
- x1-370 DNS reported LAN hostname 192.168.1.79; independent xwing LAN
  observer could not establish TCP/22, TCP/18320 or ARP neighbor
  (INCOMPLETE/FAILED) for that address.
- x1 and xwing remained reachable. This is evidence of a host/link/address
  outage, not proof of physical power state, root cause or services.
- x1 fleet-node-health returns HTTP 200 healthy=true while no default
  inference route exists. Host liveness is NOT inference readiness.

## Implementation

- glm53_availability_probe.py: bounded nonredirecting GET-only transport
  and catalog check, without any route-admission authority.
- glm53_outage_observer.py: one-shot bounded sampler, Linux flock against
  concurrent runs, mode-0600 private JSONL evidence, atomic private state,
  refusal of symlink/hardlink/insecure paths and corrupt state, two 8MiB
  bounded journal segments (previous + current).
- Two consecutive failed samples escalate REMOTE_UNREACHABLE. HTTP 200
  or catalog recovery NEVER makes MODEL_READY. Three consecutive reachable
  samples merely establish transport observation.
- The systemd user service has a 15s timeout, MemoryMax=96M, CPUQuota=15%,
  read-only home/system except the dedicated private state directory.
  The user timer runs it every 60 seconds.
- The pinned source lives at a versioned home-local library path, not
  the moving Git worktree. Linux user lingering is already enabled on x1.

## Installation and rollback

Install on x1-370 only. Copy the two reviewed sources into the versioned
home library and verify SHA256; create the private state directory, install
named user-systemd units, daemon-reload, run a one-shot check; verify the
state and journal; then enable the timer and check a second observation.

Rollback stops and disables only colibri-glm53-availability-observer.timer.
Stop the named oneshot only if running; remove the two named unit files and
reload the user systemd manager. Preserve incident history. Do not touch
other inference units or restart Joyner without independent provenance.

## Remaining gate for actual inference service

Observation is not failover or GLM production serving. Production requires
verified loaded-generation proof and exact model/binary identity,
authenticated per-owner fences, admitted compatible fallback worker,
revocation and stale-completion protection, 72h serving/fault-injection
soak, bounded memory/SSD/GPU usage, and explicit recovery receipts.

**GLM production remains HOLD.**
