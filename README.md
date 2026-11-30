# Felixitas harness + llama.cpp fork

The runtime stack for **Felixitas**, an agentic coding model built for laptop-class hardware (about 15 tok/s on a
4 GB RTX 3050 laptop): a llama.cpp fork with a built-in coding agent, and an OpenAI-compatible gateway with
MemGPT-style virtual context for long agent sessions. Made to sit under [Hermes Agent](https://hermes-agent.nousresearch.com).

```
Hermes Agent ──/v1──▶ felix-gateway :8090 ──▶ llama-server :8080   (Felixitas llama.cpp fork)
     │                    ▲   virtual context · anti-loop · thinking budget · buffered SSE
     └──MCP──▶ llama_agent_mcp.py ──▶ llama-agent-server :8081 ──┘   (delegated sub-tasks)
```

The model weights live on Hugging Face (`EuroswarmsInstitute/felixitas`).

## Contents

| Path | What |
|---|---|
| `harness/felix_gateway.py` | The endpoint. Virtual context: old turns are evicted in blocks to a per-conversation SQLite FTS5 archive, folded into a running summary, and recalled on demand (automatic BM25 recall plus a hidden `archive_search` tool the gateway runs itself). Anti-loop: a reply that would repeat the previous tool call is re-sampled. Error guard: after three identical tool errors in a row, the latest tool result is annotated with that tool's schema (or, for a tool that does not exist, the real tool list). Length rescue for replies cut off before a tool call. Per-step thinking budget. Prompt-cache friendly: when a client drops the model's earlier reasoning from the history, the gateway puts it back (`--restore-reasoning`) and asks the template to keep past reasoning (`--preserve-thinking`), so the prompt prefix stays identical turn to turn. Qwen3.6 is a hybrid DeltaNet model whose recurrent state cannot roll back, so a changed prefix would otherwise make llama-server re-process the whole context on every agent turn. Advertises a 1M context. |
| `harness/llama_agent_mcp.py` | MCP stdio server: `llama_agent_delegate(task, working_dir, max_iterations)` for Hermes, with a safe permission policy. |
| `harness/start_harness.sh` | Starts llama-server -> gateway -> llama-agent-server; `stop` to stop. Runs the model server under `thermal_guard.sh`. |
| `harness/test_gateway.py` | End-to-end test of the gateway against a fake llama-server (no model needed). |
| `llama.cpp/felixitas-fork.patch` | The fork as one patch on upstream llama.cpp `e087c6c`: llama-agent (`llama-agent`, `llama-agent-server`, ported from gary149/llama-agent and adapted to the current server API), the `moestat` expert-statistics tool, and an expert-selection bias in the MoE graph. |
| `llama.cpp/build_fork.sh` | Fetches upstream at `e087c6c`, applies the patch, builds `llama-server`, `llama-agent`, `llama-agent-server`. |
| `hermes/config.yaml` | Hermes Agent configuration (custom provider + llama-agent MCP server). |
| `docs/harness.md` | Design and operation notes. |

## Quick start

```bash
bash llama.cpp/build_fork.sh 86                     # CUDA arch (86 = RTX 30xx); omit the argument for CPU-only
hf download EuroswarmsInstitute/felixitas felixitas-r2-iq3.gguf --local-dir models
pip install aiohttp
harness/start_harness.sh                             # endpoint: http://127.0.0.1:8090/v1, model "felixitas"
python3 harness/test_gateway.py                      # optional: gateway self-test, no model needed
harness/start_harness.sh stop
```

Knobs: `CTX` (real context, default 32768; 64k does not fit a 4 GB GPU at the fast `NCMOE=31` setting, and the gateway advertises 1M to clients regardless), `NCMOE` (expert layers kept on the CPU, default 31), `THREADS` (4),
`MODEL`, `BIN`, `AGENT=0` to skip llama-agent-server.

For Hermes Agent, merge `hermes/config.yaml` into `~/.hermes/config.yaml` and set the path of `llama_agent_mcp.py`.

See `THIRD_PARTY_NOTICES.md` for the licenses of the bundled third-party code.
