#!/usr/bin/env bash
set -euo pipefail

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
