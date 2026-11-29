#!/bin/bash
# Felixitas coding harness (laptop): llama-server (our fork) -> felix-gateway -> {Hermes Agent, llama-agent-server}.
#
#   Hermes Agent ──/v1──▶ felix-gateway :8090 ──▶ llama-server :8080 (felixitas IQ3, RTX 3050 + CPU experts)
#        │                    ▲  virtual context (archive + summary + recall), anti-loop, buffered SSE
#        └─MCP─▶ llama_agent_mcp.py ─▶ llama-agent-server :8081 ─┘ (delegated sub-tasks; its own compaction)
#
# HEAVY: loads the 8.3 GB model (GPU + ~11 GB RAM, all CPU cores busy while generating). Per the machine rules, only
# start it when the user wants it (never as a background test). Stop with: tools/harness/start_harness.sh stop
#
# Knobs (env): CTX real context (default 32768: 64k does not fit 4 GB VRAM at NCMOE=31; the gateway advertises 1M),
#   NCMOE expert layers kept on CPU (31 = the measured 15.5 tok/s config at 8k; raise if VRAM runs out at large CTX),
#   THREADS (4), MODEL, AGENT=0 to skip llama-agent-server, NO_LIMIT=1 to skip the systemd memory cap.
# Thermal: llama-server runs under tools/harness/thermal_guard.sh (SIGSTOP >= 93 C, SIGCONT <= 80 C); log runs/harness/thermal.log
set -u
H=$(cd "$(dirname "$0")/.." && pwd)   # repo root (this script lives in harness/)
B=${BIN:-$H/llama.cpp/llama.cpp-felixitas/build/bin}; AB=${AGENT_BIN:-$B}   # llama-server | llama-agent-server
# model: hf download EuroswarmsInstitute/felixitas felixitas-r2-iq3.gguf --local-dir models
MODEL=${MODEL:-$H/models/felixitas-r2-iq3.gguf}; CTX=${CTX:-32768}; NCMOE=${NCMOE:-31}; THREADS=${THREADS:-4}
RUN=${XDG_RUNTIME_DIR:-/tmp}/felix-harness; mkdir -p $RUN; LOGS=$H/runs/harness; mkdir -p $LOGS
PY=${PYTHON:-python3}

stop() { for f in $RUN/*.pid; do [ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null; rm -f "$f"; done; echo "harness stopped"; }
[ "${1:-}" = stop ] && { stop; exit 0; }
[ -x $B/llama-server ] || { echo "no llama-server in $B (build the fork first: bash llama.cpp/build_fork.sh 86)"; exit 1; }
[ -f "$MODEL" ] || { echo "model not found: $MODEL"; exit 1; }
$PY -c "import aiohttp" 2>/dev/null || { echo "python needs aiohttp (pip install aiohttp)"; exit 1; }
CAP=""; [ "${NO_LIMIT:-0}" = 1 ] || CAP="systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0"

# 1) model server: deploy config from the 11-28 laptop benchmarks + hybrid-model cache checkpoints, one slot
$CAP nice -n 10 $B/llama-server -m "$MODEL" --host 127.0.0.1 --port 8080 --jinja -np 1 -c $CTX \
  -ngl 99 -ncmoe $NCMOE -ctk q8_0 -ctv q8_0 -ub 128 -fa on -t $THREADS --ctx-checkpoints 12 \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 --alias felixitas > $LOGS/llama-server.log 2>&1 &
echo $! > $RUN/llama-server.pid
# thermal guard: pause the model server at >=93 C, resume at <=80 C (98 C measured in prefill at max fans)
$H/harness/thermal_guard.sh $(cat $RUN/llama-server.pid) 93 80 >> $LOGS/thermal.log 2>&1 &
echo $! > $RUN/thermal.pid
for i in $(seq 120); do curl -s localhost:8080/health | grep -q ok && break; sleep 2; done
curl -s localhost:8080/health | grep -q ok || { echo "llama-server failed to start, see $LOGS/llama-server.log"; stop; exit 1; }

# 2) gateway (what Hermes talks to)
$PY $H/harness/felix_gateway.py --upstream http://127.0.0.1:8080 --listen 8090 --real-ctx $CTX \
  --reserve $(( CTX / 4 )) --db $HOME/.felix/gateway.db > $LOGS/gateway.log 2>&1 &
echo $! > $RUN/gateway.pid

# 3) llama-agent-server (delegate sub-agent), inference through the gateway (anti-loop applies)
if [ "${AGENT:-1}" = 1 ] && [ -x $AB/llama-agent-server ]; then
  $AB/llama-agent-server --backend http --server-url http://127.0.0.1:8090 --port 8081 > $LOGS/llama-agent-server.log 2>&1 &
  echo $! > $RUN/llama-agent-server.pid
fi
sleep 2
echo "felixitas harness up:"
echo "  OpenAI endpoint for Hermes : http://127.0.0.1:8090/v1   (model: felixitas)"
echo "  llama-agent-server          : $( [ -f $RUN/llama-agent-server.pid ] && echo http://127.0.0.1:8081 || echo 'not running (binary missing or AGENT=0)')"
echo "  gateway stats               : curl -s localhost:8090/felix/stats"
echo "  logs                        : $LOGS/"
