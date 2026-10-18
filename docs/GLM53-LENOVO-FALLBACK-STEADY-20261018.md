# Restricted fallback: Lenovo LFM CPU | physical bounded load

October 18, 2026. PRODUCTION ADMISSION HOLD. No GLM traffic was moved.

## Verified running artifacts

Candidate: existing Lenovo fleet-cpu.service; pinned PID 842593.
CPU-only LFM2.5 1.2B Q8_0 on llama-server.
- Executable SHA256: 56195f47a71aa24c1b89f07c14a510c7b1749cc8c519a0174a4116706a2eea50
- GGUF SHA256: c40c8a9239dbc2d8874c5508110b9b1f3d325376eecffdba7bce2dcb49a0207c
- Checkpoint file size: 1,246,255,456 bytes.
The GGUF digest is a local file hash, NOT attestation of a running model.
The service remained active at the same PID after both trials.
The small model is NOT equivalent to GLM-5.3 321B.
The service listens on 0.0.0.0; client network policy requires review.

## Bounded sequential generation

glm53_fallback_steady.py is plan-only unless explicitly run.
Hard caps: <=16 requests, <=8 tokens/request, 180s total,
15s per HTTP request. It contacts localhost:1234 on Lenovo only,
pins executable SHA256 and catalog model ID, and checks RAM, swap,
PSI full avg10 and service PID before each request. No router changes.

Physical varied-prompt run:
- 12 / 12 successful requests, zero errors, 65 completion tokens.
- p50 request wall: 564.33 ms; p95 nearest-rank: 866.10 ms (n=12).
- Completion tokens / sum request wall time: 9.156 tokens/s.
- No resource or process-identity aborts; binary digest unchanged.

This is NOT a 72h soak, long-context benchmark, 99th-percentile
latency estimate, output-quality reference test, or production SLA.

## Synthetic overlapping response attribution

glm53_fallback_overlap.py is also plan-only without explicit opt-in.
Two local client threads submit independent artificial ORANGE/PURPLE
prompts, checking each completion for its own keyword and absence of
the other keyword. Actual response text is not stored.

- 3/3 overlapping pairs passed, six responses, zero cross-keyword
  observations; max individual latency 1,129.48ms.
- The service and RAM/swap headroom remained healthy after completion.
- These are synthetic labels, NOT authenticated separate users.
  The result does NOT prove tenant isolation, request custody, revocation,
  or owner-bound tracing.

Versioned script hashes deployed on Lenovo:
- glm53_fallback_steady.py SHA256:
  84389c73daaf62ff2d1e48e518298d741ba36ff13c218f1335260bfc6396f138
- glm53_fallback_overlap.py SHA256:
  432e18792ebeb972a30a4605608b632b41ecc4149bcdf33d30342c6941580f0b

Payload-free physical receipts:
- benchmarks/joyner-glm53-20261016/lenovo-lfm-steady-12x8-20261018.json
- benchmarks/joyner-glm53-20261016/lenovo-lfm-overlap-3pair-20261018.json

## Remaining production gates

1. Obtain fresh canonical AssistX/Auto-Router runtime/model/access
   path/capacity approval, trusted execution receipts, owner-bound
   generation/lease fencing and revocation (Auto-Router #37 and #52).
2. Test two truly authenticated principals, cancellation, incomplete
   streaming and retries through the gateway. Validate direct listener
   access controls; loopback synthetic labels are insufficient.
3. Restrict degraded fallback to a verified task-capability subset:
   the LFM 1.2B cannot silently replace GLM 321B for all workloads.
4. Prove fault injection, rollback, p95/p99 realistic latency/resource
   budgets, host recovery and a 72-hour serving soak before admission.
5. Independently investigate Joyner console/LAN/Tailnet outage root cause.

Current verdict: LENOVO_CPU_TEST_CANDIDATE, not an admitted production
fallback. All existing production services and routing were untouched.

## P0 remote-listener exposure discovery (read-only LAN probe)

At ~15:14 EDT on October 18, x1-370 successfully performed an
unauthenticated GET of http://192.168.1.82:1234/v1/models, receiving
HTTP 200 and listing lenovo-lfm-cpu. Lenovo's existing llama-server
service reports --host 0.0.0.0 and ss confirms a wildcard listener.
This proves network-accessible model *metadata*, not necessarily that a
POST to the inference route would succeed without auth. We did NOT
attempt an external POST or modify firewalls, Tailscale ACLs, unit bind
addresses, or gateways.

This is a production security P0: before any admitted fallback,
inventory known direct-model callers and independently demonstrate
that only the approved authenticated and owner-fenced request path can
generate. Tightening the bind to loopback without a dependency
inventory might break existing permitted fleet consumers. Do not infer
access-policy correctness from successful loopback model tests.
