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
VLLM_VERSION=0.35.0
VLLM_COMMIT=4cc0dd4cb95e7cbe783e2532778520cfda95b914  # tag v0.35.0, for the .proto the binary was built from
PROTO_SHA256=d26377bd8e33861c4bb83ed0abf94dd7ddd1cf2c9a45f244d0ceebb73a4b8f5b

uv venv -q --allow-existing -p 3.12 "$ROOT/.venvs/vllm_rust"
uv pip install -q -p "$PY" --no-deps --require-hashes -r - <<EOF
vllm==$VLLM_VERSION \
  --hash=sha256:c83a6cbd23f42e80015d7952c68addc8c4d5605fe13f8374c48d927024ddfe4c \
  --hash=sha256:c1d271311e83a8272ef2b596f28f1145599dde26acdcc38046bb306fc762475b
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
