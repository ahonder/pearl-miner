#!/usr/bin/env bash
# Pearl Madenci - HiveOS kurulumu (bir kez calisir; elle de calistirilabilir: ./setup.sh)
set -euo pipefail
cd "$(dirname "$0")"
DIR="$(pwd)"
PEARL_COMMIT="adbfbbac351311859f7f662060f40ef6e57fe109"
say() { echo "[kurulum $(date +%H:%M:%S)] $*"; }

say "sistem paketleri"
if ! command -v cc >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1 || ! command -v jq >/dev/null 2>&1; then
  apt-get update -qq || true
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential curl jq ca-certificates pkg-config >/dev/null
fi

say "uv + Python 3.12"
export UV_INSTALL_DIR="$DIR/bin" UV_PYTHON_INSTALL_DIR="$DIR/python" UV_CACHE_DIR="$DIR/.uvcache"
if [[ ! -x "$DIR/bin/uv" ]]; then curl -LsSf https://astral.sh/uv/install.sh | env INSTALLER_NO_MODIFY_PATH=1 sh; fi
UV="$DIR/bin/uv"
"$UV" python install 3.12
[[ -x "$DIR/env/bin/python" ]] || "$UV" venv --python 3.12 "$DIR/env"
PY="$DIR/env/bin/python"

say "Python paketleri (CuPy + CUDA 12.9 bilesenleri, ~1-2 GB indirme)"
"$UV" pip install --python "$PY" "cupy-cuda12x[ctk]==14.2.0" numpy blake3 nvidia-ml-py maturin

say "pearl_mining modulu"
if ls "$DIR"/wheels/*.whl >/dev/null 2>&1; then
  say "hazir paket bulundu, kuruluyor"
else
  say "kaynaktan derleniyor (Rust; zayif islemcide 20-40 dk surebilir)"
  if ! command -v cargo >/dev/null 2>&1 && [[ ! -x "$HOME/.cargo/bin/cargo" ]]; then
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
  fi
  export PATH="$HOME/.cargo/bin:$PATH"
  if [[ ! -d "$DIR/src/pearl-$PEARL_COMMIT" ]]; then
    mkdir -p "$DIR/src"
    curl -fsSL "https://github.com/pearl-research-labs/pearl/archive/$PEARL_COMMIT.tar.gz" | tar -xz -C "$DIR/src"
  fi
  mkdir -p "$DIR/wheels"
  ( cd "$DIR/src/pearl-$PEARL_COMMIT/py-pearl-mining" && "$DIR/env/bin/maturin" build --release -i "$PY" -o "$DIR/wheels" )
fi
"$UV" pip install --python "$PY" "$DIR"/wheels/*.whl

say "dogrulama"
"$PY" - <<'P'
import cupy as cp, pearl_mining, blake3, numpy
n = cp.cuda.runtime.getDeviceCount()
print("GPU sayisi:", n)
for i in range(n):
    p = cp.cuda.runtime.getDeviceProperties(i)
    print(" ", i, p["name"].decode(), "sm_%d%d" % (p["major"], p["minor"]), "SM:", p["multiProcessorCount"])
x = cp.arange(10); assert int(x.sum()) == 45
print("CUDA ok, pearl_mining ok")
P
touch "$DIR/env/.ok"
say "KURULUM TAMAM"
