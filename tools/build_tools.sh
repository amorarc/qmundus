#!/usr/bin/env bash
# Build sd-cli and llama-server with CUDA, at the versions qmundus was made with, into tools/bin.
# Needs git, cmake, a C++ compiler and the CUDA toolkit (nvcc). Usage: tools/build_tools.sh [jobs]
set -euo pipefail
cd "$(dirname "$0")"; JOBS=${1:-$(nproc)}; mkdir -p src bin
for tool in git cmake c++ nvcc; do command -v $tool >/dev/null || { echo "$tool not found. Install it first; nvcc comes with the CUDA toolkit, often in /usr/local/cuda/bin" >&2; exit 1; }; done
get() { [ -d "src/$2" ] || git clone -q "$1" "src/$2"; git -C "src/$2" checkout -q "$3"; git -C "src/$2" submodule update -q --init --recursive; }
get https://github.com/leejet/stable-diffusion.cpp sd.cpp 400a53052b71177602590abfb33f8a39829d7d0a
get https://github.com/ggml-org/llama.cpp llama.cpp e5a20b0c0a5a891c64dcd2b03514d39d8821fbe6
cmake -S src/sd.cpp -B src/sd.cpp/build -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON -DSD_WEBP=OFF -DSD_WEBM=OFF  # only PNG is used; WebP does not link with gcc 9
cmake --build src/sd.cpp/build -j "$JOBS" --target sd-cli
cmake -S src/llama.cpp -B src/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build src/llama.cpp/build -j "$JOBS" --target llama-server
cp src/sd.cpp/build/bin/sd-cli src/llama.cpp/build/bin/llama-server bin/
ls -la bin
