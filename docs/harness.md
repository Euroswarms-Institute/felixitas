# Felixitas coding harness

One OpenAI-compatible endpoint for Hermes Agent, backed by our llama.cpp fork serving Felixitas, with MemGPT-style
virtual context, anti-loop sampling, and llama-agent as a delegate sub-agent.

```
Hermes Agent ──/v1──▶ felix-gateway :8090 ──▶ llama-server :8080   (our fork: felixitas-*-iq3.gguf)
     │                    ▲   virtual context · anti-loop · buffered SSE · reply cap
     └──MCP──▶ llama_agent_mcp.py ──▶ llama-agent-server :8081 ──┘   (sub-tasks; bash/read/write/edit/glob)
```

## Pieces

| File | Role |
|---|---|
| `harness/felix_gateway.py` | The endpoint Hermes uses. Virtual context: block eviction of old turns into a per-conversation SQLite FTS5 archive, recursive running summary in the system prompt, automatic BM25 recall into the latest message, and a hidden `archive_search` tool the gateway executes itself. Anti-loop: a reply that repeats the previous tool call is re-sampled (temp 1.0+, DRY, new seed). Advertises a 1M context so Hermes rarely compresses on its own. | Per-step thinking budget (`--reasoning-budget`, default 4096 tokens; the fork forces the end of reasoning with a short "time to act" message): 3 of 4 DeepSWE agents were seen spending 13-15k tokens (~20 min on the laptop-class GPU budget) thinking inside a single step.
| `harness/llama_agent_mcp.py` | MCP stdio server exposing `llama_agent_delegate(task, working_dir, max_iterations)` to Hermes; drives llama-agent-server sessions and answers permission prompts with a safe policy. |
| `llama.cpp fork: tools/agent/ (in felixitas-fork.patch)` | llama-agent (gary149/llama-agent, MIT) ported into our fork: `llama-agent` CLI + `llama-agent-server`. See `NOTICE.micromax`. |
| `harness/start_harness.sh` | Starts llama-server → gateway → llama-agent-server with the laptop deploy config. `… stop` to stop. |
| `harness/test_gateway.py` | End-to-end test of the gateway against a fake llama-server (no model). |

### Why not run the Letta server itself
The current Letta server (Letta Code App Server) is an agent of its own. Its OpenAI endpoint (`/v1/chat/completions`
with model = Letta agent id) drives *its* agent loop and tools; a caller's own `tools` are not passed through
(client-side tools exist only on its WebSocket protocol). Put under Hermes it would replace Hermes' agent rather than
extend its context. So the gateway implements MemGPT's mechanism directly at the endpoint: main context = system
prompt + summary + pinned task + FIFO tail, recall storage = FTS5 archive, function chaining for `archive_search`.

### Prompt-cache friendliness (matters on the laptop)
Felixitas is a hybrid model (Gated DeltaNet + attention), so llama-server can only resume from saved state
checkpoints, and prefill runs partly on the CPU. The gateway therefore evicts in large blocks (85% → 55% of the
budget): between evictions the prompt prefix is byte-identical and only the new turn is processed.
`--ctx-checkpoints 12` keeps resume points.

## Build (laptop, one-time; heavy — run it when the machine is free)

```bash
bash llama.cpp/build_fork.sh 86     # upstream llama.cpp @ e087c6c + felixitas-fork.patch; 86 = RTX 30xx CUDA arch
```

## Run

```bash
harness/start_harness.sh          # CTX=65536 NCMOE=31 THREADS=4 by default
curl -s localhost:8090/felix/stats      # evictions, recalls, archive calls, anti-loop resamples
harness/start_harness.sh stop
```

## Hermes Agent configuration (`~/.hermes/config.yaml`)

```yaml
model:
  provider: custom
  default: felixitas
  base_url: http://127.0.0.1:8090/v1
  api_key: local                      # any value; set FELIX_GATEWAY_KEY on the gateway to require one
  context_length: 1048576             # pin it (the gateway also reports this on /v1/models)

providers:
  felix:
    api: http://127.0.0.1:8090/v1
    transport: chat_completions
    request_timeout_seconds: 3600     # long agent steps on a laptop
    stale_timeout_seconds: 900

compression:
  enabled: true                       # stays as a safety net; with a 1M window it triggers at ~500k tokens
  threshold: 0.50

mcp_servers:
  llama_agent:
    command: python3
    args: ["/path/to/felixitas/harness/llama_agent_mcp.py", "--agent-url", "http://127.0.0.1:8081", "--timeout", "3500"]
    timeout: 3600                     # Hermes' MCP tool-call default is 300 s; delegated tasks run much longer
```
The tool appears to the model as `mcp_llama_agent_llama_agent_delegate` or `mcp__llama_agent__llama_agent_delegate`
(the Hermes guide and reference pages disagree on the prefix; check `/tools` in a live session).

Notes:
- Hermes keeps `reasoning_content` as a trace; the visible answer is in `content` (the gateway passes both).
- Streaming: the gateway answers streaming requests with a buffered SSE stream (heartbeat chunks while the full
  pipeline runs). If Hermes' stream stale timer still fires on very long steps, raise `stale_timeout_seconds`, or
  start the gateway with `--stream passthrough` (live tokens; no anti-loop on streamed requests).
- Hermes' own memory (`~/.hermes/memories/`, `session_search`) is independent of the gateway archive and keeps
  working; the gateway archive is per conversation (`~/.felix/gateway.db`).
- Exposing the endpoint beyond localhost: set `FELIX_GATEWAY_KEY` and `--host 0.0.0.0`, and use the same key in
  Hermes.

## Status (2026-11-29)
- Gateway: 17/17 end-to-end checks pass against a fake llama-server. Not yet run against the real model on the laptop.
- llama-agent port: patches apply cleanly to our fork (upstream e087c6c); after porting the local backend to the
  `common_chat_session` API, `llama-agent` + `llama-agent-server` compile (Colab CPU build, exit 0).
- MCP bridge: tested against a fake llama-agent-server (handshake, SSE parsing, permission policy).
- Laptop: 15.03 tok/s generation at 8k context (deploy config); CPU reaches 98 C in long prefills even at max fans,
  hence the thermal guard.
- Anti-loop: verified against a real llama-server on Colab (DRY parameters accepted; resampling unit-tested).
