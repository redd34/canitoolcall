#!/usr/bin/env bash
# Build .venvs/vllm_rust for canitoolcall's vllm_rust adapter (Linux only: vLLM publishes no macOS wheel).
#
# Installs the pinned vLLM wheel without its dependencies. The adapter only runs
# the vllm-rs binary in it and stands in for the engine over gRPC, so neither
# torch nor a model is needed.
#
# Exit codes: 0 ready; 3 this platform cannot run the engine, and no venv is
# created; anything else is a setup failure.
set -euo pipefail

if [[ "$(uname -s)" != Linux ]]; then
  echo "vllm_rust: not set up: Linux only (vLLM publishes no $(uname -s) wheel)" >&2
  exit 3
fi
command -v setpriv >/dev/null || { echo "vllm_rust: not set up: setpriv (util-linux) is required" >&2; exit 3; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$ROOT/.venvs/vllm_rust/bin/python"
VLLM_VERSION=0.36.0
VLLM_COMMIT=770a0d5eab903ce8c34f7fd24334cb190dabae94  # tag v0.36.0, for the .proto the binary was built from
PROTO_SHA256=07eee8e7d8dbfea7a40817d45a14f333475d4d01e686262dda4190eeab8ea5f8

uv venv -q --allow-existing -p 3.12 "$ROOT/.venvs/vllm_rust"
uv pip install -q -p "$PY" --no-deps --require-hashes -r - <<EOF
vllm==$VLLM_VERSION \
  --hash=sha256:e85d962c84a5b1187ff8521b716669be83b97e2d667bf01a5219c6e9b8559c45 \
  --hash=sha256:5c3646be753395bb16f0f393ff9d9c4b2200037fa76ecf3438d0cbc8d08ca675
EOF
uv pip install -q -p "$PY" grpcio-tools==1.86.1 grpcio==1.86.1 protobuf==7.37.0 huggingface-hub==1.33.0

PROTO="$(mktemp -d)"
trap 'rm -rf "$PROTO"' EXIT
curl -fsSL --retry 3 -o "$PROTO/inference.proto" \
  "https://raw.githubusercontent.com/vllm-project/vllm/$VLLM_COMMIT/rust/proto/inference.proto"
echo "$PROTO_SHA256  $PROTO/inference.proto" | sha256sum -c --quiet -
SITE="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
"$PY" -m grpc_tools.protoc -I "$PROTO" --python_out="$SITE" inference.proto

"$SITE/vllm/vllm-rs" --version
