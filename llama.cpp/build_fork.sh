#!/bin/bash
# Rebuild the Felixitas llama.cpp fork = upstream ggml-org/llama.cpp @ e087c6c + felixitas-fork.patch
# (llama-agent port from gary149/llama-agent (MIT), moestat tool, qwen35moe expert-selection bias, agent CMake fixes).
# Usage: [JOBS=N] bash build_fork.sh [CUDA_ARCH]   e.g. 86 for RTX 30xx; omit for a CPU-only build.
# JOBS (default 4): parallel compile jobs; nvcc jobs can take 1-3 GB RAM each, lower it on small-RAM machines.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE" && mkdir -p llama.cpp-felixitas && cd llama.cpp-felixitas
[ -d .git ] || { git init -q; git remote add origin https://github.com/ggml-org/llama.cpp; }
git fetch -q --depth 1 origin e087c6c4e7bf6b773a6d3cf6c5bdd41fa6d9e2c1 && git checkout -q FETCH_HEAD
git apply "$HERE/felixitas-fork.patch"
if [ -n "${1:-}" ]; then CUDA="-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$1"; else CUDA="-DGGML_CUDA=OFF"; fi
cmake -B build $CUDA -DGGML_NATIVE=ON -DLLAMA_BUILD_SERVER=ON -DCMAKE_BUILD_TYPE=Release
nice -n 19 cmake --build build -j${JOBS:-4} --target llama-server llama-agent llama-agent-server
ls -la build/bin/ | grep -E 'llama-(server|agent)'
