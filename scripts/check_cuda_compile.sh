#!/usr/bin/env bash
# Confere se o kernel CUDA (visionengine/csrc/visionengine_ops_kernels.cu) compila para as
# GPUs NVIDIA RTX 20, 30 e 40 (sm_75, sm_80, sm_86, sm_89), mesmo numa máquina sem GPU.
#  - Com o CUDA Toolkit instalado: usa o nvcc.
#  - Sem ele: usa o clang com os cabeçalhos do CUDA dos pacotes pip (nvidia-cuda-runtime-cu12,
#    nvidia-cuda-nvcc-cu12 e nvidia-cuda-cccl-cu12). Passe CUDA_PATH=<pasta> para escolher.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=visionengine/csrc/visionengine_ops_kernels.cu
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
ARCHS=(sm_75 sm_80 sm_86 sm_89)

if command -v nvcc >/dev/null 2>&1; then
  for a in "${ARCHS[@]}"; do
    nvcc -std=c++17 -O2 -arch="$a" -c "$SRC" -o "$OUT/k_$a.o"
    echo "ok: $a (nvcc)"
  done
  exit 0
fi

if ! command -v clang++ >/dev/null 2>&1; then
  echo "Precisa do nvcc (CUDA Toolkit) ou do clang++ para conferir o kernel CUDA." >&2
  exit 1
fi
CUDA_PATH=${CUDA_PATH:-}
if [ -z "$CUDA_PATH" ]; then
  echo "Sem nvcc: defina CUDA_PATH com uma pasta no formato do CUDA (include/, nvvm/libdevice/, version.txt)." >&2
  echo "Veja o README (seção 'Conferir o CUDA sem GPU')." >&2
  exit 1
fi
for a in "${ARCHS[@]}"; do
  clang++ -x cuda --cuda-path="$CUDA_PATH" -nocudalib -Wno-unknown-cuda-version -Xclang -target-sdk-version=12.3 \
    --cuda-gpu-arch="$a" --cuda-device-only -O2 -std=c++17 -S -o "$OUT/k_$a.ptx" "$SRC"
  n=$(grep -c "^.visible .entry" "$OUT/k_$a.ptx" || true)
  echo "ok: $a (clang, $n kernels no PTX)"
done
