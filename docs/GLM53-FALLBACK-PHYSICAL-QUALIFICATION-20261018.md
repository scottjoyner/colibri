# GLM-5.3 | Physical fallback qualification — October 18, 2026

**Decision: NO-GO for automatic GLM failover; fallback research candidate
identified.** This is a controlled two-level qualification: passive
host/model preflight and, only when explicitly requested, one bounded
inference token generated locally on a specific existing operator-owned
runtime. It is not an admission, signer-controlled witness, production
deployment, or compatibility test with GLM-5.3.

## Why this matters for 24/7 operation

Joyner's R9700 GLM-5.3 checkpoint remains unavailable from both x1
Tailscale and xwing LAN. The two existing read-only observers and
deduplicated coordinator remain enabled on those nodes.

The prior investigation showed empty LM Studio catalogs on x1 and
unavailable native LM Studio :1234 on xwing. Further read-only inventory
on Destroyer and Lenovo identified existing llama-server processes with
specific model IDs and healthy HTTP responses:

| Node | Existing user service | Model in /v1/models | Physical check |
| --- | --- | --- | --- |
| Lenovo | fleet-cpu.service (:1234) | lenovo-lfm-cpu | **PASS one token** |
| Lenovo | fleet-igpu.service (:1236) | lenovo-ling-specialist | **FAIL 12s timeout** |
| Destroyer | k2-1b.service (:1235) | k2-1b | **NO-GO RAM/swap preflight** |
| Destroyer | ornith-35b.service (:1236) | destroyer-ornith | **NO-GO RAM/swap preflight** |

All four services were already running; no service was restarted,
configuration changed, or model loaded during this qualification.

## Resource bounds and actual results

A new fixed-profile probe at
benchmarks/joyner-glm53-20261016/glm53_fallback_qualify.py
runs ON the candidate machine, only against 127.0.0.1.
It requires an exact pinned service name and model catalog identity,
healthy endpoint, >=2GiB MemAvailable, >=512MiB SwapFree, zero
memory PSI full avg10, an explicit --allow-one-token-generation flag,
a 12-second HTTP timeout, and a one-token nonstreaming chat request.
The default is GET-only.

The exact version-pinned local Python source SHA256 on both Lenovo
and Destroyer was:
319a0f7099eebf4e9fae90b8e006b13348a4fb2a0ef2bc921c0bab06f0cc5d68.

Lenovo CPU pass: 1 completion token, model id lenovo-lfm-cpu,
wall=319.27ms, 8,346,968 KiB RAM available, 3,914,648 KiB swap free,
memory PSI full avg10=0.0, service active. A separate earlier
one-token manual control also completed in 347ms.

Pinned CPU runtime identity (read-only /proc binary digest):
- Binary: /home/scott/fleet-data/bin/llama-server
- SHA256: 56195f47a71aa24c1b89f07c14a510c7b1749cc8c519a0174a4116706a2eea50
- Service: fleet-cpu.service, MainPID=842593 at sampling
- Model path: local LFM2.5-1.2B-Instruct-Q8_0 GGUF
- GPU offload disabled (-ngl 0)
- This identifies the process executable, NOT a signed model-weight
  attestation or successful multi-user delegation.

Lenovo iGPU: the bounded POST to lenovo-ling-specialist timed out
after 12 seconds, and the server logged a cancelled task. It
subsequently still returned health HTTP200; **health green does NOT
prove inference readiness**. An immediate RAM PSI increase was observed
and later returned to zero. Do not retry, preload or admit this path
without a separate latency and driver diagnosis. Process binary SHA256
4f4682703b7c532729d7e1ff3719f1aa63962dee51839a8de4c9a05fadde99ac
but neither this digest nor catalog state proves correct model weights.

Destroyer: both endpoints passed earlier GET catalog and health, but
MemAvailable about 3,633,476 KiB and SwapFree ~1,476 KiB, below the
512MiB safe free-swap threshold. The pinned preflight refused to
issue an inference POST for either candidate. No performance inference
or readiness claim follows; these are explicit NO-GO decisions.

## Release boundary

The payload-free physical receipts are under
benchmarks/joyner-glm53-20261016/:
- lenovo-lfm-cpu-20261018.json
- lenovo-ling-specialist-20261018.json
- destroyer-k2-1b-20261018.json
- destroyer-ornith-20261018.json

Every receipt explicitly says admission_verified=false,
owner_bound_execution_verified=false, failover_authorized=false,
model_compatible_with_glm53=false, and decision=HOLD.

A single one-token check cannot establish sustained load, token accuracy,
reliable GPU/SSD behavior, 99th-percentile latency, per-user ownership,
encrypted trace custody, or permission to route GLM user prompts to a
small fallback model. Do not treat LFM 1.2B as semantically equivalent
to GLM 321B. Downshifting requires explicit task capability policy,
authorized client consent where needed, and a safe explanation of
reduced functionality.

Current Auto-Router P0 issues #37 and #52 require fresh canonical
runtime/model/path/capacity authority and two-user execution receipt
proof before automatic provider dispatch. We did not refresh, bypass,
or infer an approved projection from local HTTP model catalogs.

## Minimal next experiment

1. Obtain fresh independent admission and exact model/source identity for
   Lenovo CPU, including per-user delegated authority and revocation.
2. Run an isolated two-user 10-100 request workload with p95, queue depth,
   cancellation, owner-bound receipts, reproducibility and failure budgets.
   Do not submit unrelated traffic or enable automatic routing yet.
3. Verify client-level **degraded-mode** compatibility against an
   explicit, restricted task subset, NOT all GLM workloads. Provide
   explicit unavailable if no admitted equivalent model exists.
4. Recover Joyner from an independent local console/management witness;
   distinguish physical power/link/DHCP from service or GPU crash.
5. Only after model compatibility, allowed admission, trace/provenance,
   rollback and 72-hour soak may limited production fallback be proposed.

No production inference routing, fleet model admission, service
restarts, background loading, or power actions were performed.
