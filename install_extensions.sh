#!/usr/bin/env bash
set -euo pipefail

if ! command -v python >/dev/null 2>&1; then
  echo "[ERROR] 'python' not found in PATH. Make sure your Conda environment is active and has python installed:" >&2
  echo "  conda activate scout-slam" >&2
  exit 1
fi

# Guard against GCC >= 14 with nvcc/cudafe++, which strips 'typename' in
# PyTorch's ATen/core/List_inl.h and fails compilation.
ACTIVE_CXX="${CXX:-c++}"
if command -v "${ACTIVE_CXX}" >/dev/null 2>&1; then
  GCC_MAJOR="$("${ACTIVE_CXX}" -dumpfullversion -dumpversion 2>/dev/null | cut -d. -f1 || echo 0)"
  if [ "${GCC_MAJOR}" -ge 14 ] 2>/dev/null; then
    FALLBACK_GXX=""
    for cand in g++-12 g++-11 /usr/bin/g++-12 /usr/bin/g++-11 /usr/bin/g++ g++-13 /usr/bin/g++-13; do
      if command -v "${cand}" >/dev/null 2>&1; then
        CAND_MAJOR="$("${cand}" -dumpfullversion -dumpversion 2>/dev/null | cut -d. -f1 || echo 99)"
        if [ "${CAND_MAJOR}" -lt 14 ] 2>/dev/null; then
          FALLBACK_GXX="$(command -v "${cand}")"
          CAND_DIR="$(dirname "${FALLBACK_GXX}")"
          CAND_BASE="$(basename "${FALLBACK_GXX}")"
          FALLBACK_GCC="${CAND_DIR}/${CAND_BASE/g++/gcc}"
          break
        fi
      fi
    done
    if [ -n "${FALLBACK_GXX}" ] && [ -x "${FALLBACK_GCC}" ]; then
      echo "[WARN] Active CXX (${ACTIVE_CXX}) is GCC ${GCC_MAJOR}, which is incompatible with nvcc + PyTorch headers."
      echo "[INFO] Switching host compiler to ${FALLBACK_GXX} (GCC ${CAND_MAJOR})."
      export CC="${FALLBACK_GCC}"
      export CXX="${FALLBACK_GXX}"
      export CUDAHOSTCXX="${FALLBACK_GXX}"
      GCC_MAJOR="${CAND_MAJOR}"
    else
      echo "[ERROR] Active CXX (${ACTIVE_CXX}) is GCC ${GCC_MAJOR}, which fails with nvcc on PyTorch's ATen/core/List_inl.h." >&2
      echo "Install GCC 12 in your Conda environment and re-activate before running this script:" >&2
      echo "  conda install -c conda-forge \"gcc_linux-64=12.*\" \"gxx_linux-64=12.*\" -y && conda deactivate && conda activate \${CONDA_DEFAULT_ENV}" >&2
      exit 1
    fi
  fi
  # GCC 13 removed transitive <cstdint> from <iostream>, breaking thirdparty/diff-gaussian-rasterization-w-pose
  if [ "${GCC_MAJOR}" -eq 13 ] 2>/dev/null; then
    export CXXFLAGS="${CXXFLAGS:-} -include cstdint"
    export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-} --pre-include=cstdint"
  fi
fi

# Compute a TORCH_CUDA_ARCH_LIST compatible with both the active GPU and the
# installed nvcc/PyTorch build (overrides any stale TORCH_CUDA_ARCH_LIST such
# as 10.0 under CUDA 11.8; set SCOUT_CUDA_ARCH to override manually).
if [ -n "${SCOUT_CUDA_ARCH:-}" ]; then
  export TORCH_CUDA_ARCH_LIST="${SCOUT_CUDA_ARCH}"
else
  TORCH_CUDA_ARCH_LIST="$(python - <<'PY'
import re, subprocess, torch

nvcc_ver = None
try:
    out = subprocess.check_output(["nvcc", "--version"], text=True, stderr=subprocess.STDOUT)
    m = re.search(r"release\s+(\d+)\.(\d+)", out)
    if m:
        nvcc_ver = (int(m.group(1)), int(m.group(2)))
except Exception:
    pass
if nvcc_ver is None and torch.version.cuda:
    parts = torch.version.cuda.split(".")
    nvcc_ver = (int(parts[0]), int(parts[1]))

max_arch = (12, 0) if (nvcc_ver is None or nvcc_ver >= (12, 8)) else ((9, 0) if nvcc_ver >= (11, 8) else (8, 6))

# Also cap to the highest arch supported by this PyTorch wheel when available
torch_arches = []
for tok in getattr(torch.cuda, "get_arch_list", lambda: [])():
    m = re.search(r"(\d+)(\d)$", tok)
    if m:
        torch_arches.append((int(m.group(1)), int(m.group(2))))
if torch_arches:
    max_arch = min(max_arch, max(torch_arches))

arches = []
if torch.cuda.is_available():
    for i in range(max(1, torch.cuda.device_count())):
        cap = torch.cuda.get_device_capability(i)
        if cap > max_arch:
            arches.append(f"{max_arch[0]}.{max_arch[1]}+PTX")
        else:
            arches.append(f"{cap[0]}.{cap[1]}")
if not arches:
    arches = [f"{max_arch[0]}.{max_arch[1]}+PTX"]

print(";".join(dict.fromkeys(arches)))
PY
)"
  export TORCH_CUDA_ARCH_LIST
fi

echo "Building CUDA extensions with TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"

python -m pip install --no-build-isolation -e thirdparty/lietorch
python -m pip install --no-build-isolation -e thirdparty/diff-gaussian-rasterization-w-pose
python -m pip install --no-build-isolation thirdparty/simple-knn
python -m pip install --no-build-isolation -e .
