import os
import os.path as osp
import re
import subprocess
from setuptools import setup
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = osp.dirname(osp.abspath(__file__))


def _get_nvcc_version():
    try:
        out = subprocess.check_output(['nvcc', '--version'], text=True, stderr=subprocess.STDOUT)
        m = re.search(r'release\s+(\d+)\.(\d+)', out)
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    if torch.version.cuda is not None:
        try:
            parts = torch.version.cuda.split('.')
            return int(parts[0]), int(parts[1])
        except Exception:
            pass
    return None


def _max_arch_for_nvcc(nvcc_ver):
    if nvcc_ver is None:
        return 120
    if nvcc_ver >= (12, 8):
        return 120
    if nvcc_ver >= (11, 8):
        return 90
    return 86


def get_nvcc_flags():
    nvcc_flags = ['-O3']
    nvcc_ver = _get_nvcc_version()
    max_arch = _max_arch_for_nvcc(nvcc_ver)

    arches = []
    ptx_arches = set()

    # Prefer the active GPU's compute capability so stale TORCH_CUDA_ARCH_LIST values
    # cannot crash PyTorch's _get_cuda_arch_flags() or emit incompatible PTX.
    if torch.cuda.is_available():
        for idx in range(max(1, torch.cuda.device_count())):
            major, minor = torch.cuda.get_device_capability(idx)
            val = major * 10 + minor
            if val > max_arch:
                arches.append(max_arch)
                ptx_arches.add(max_arch)
            else:
                arches.append(val)

    if not arches:
        env_arches = os.environ.get('TORCH_CUDA_ARCH_LIST', '').strip()
        if env_arches:
            for token in re.split(r'[;,\s]+', env_arches):
                token = token.strip()
                if not token:
                    continue
                has_ptx = token.endswith('+PTX')
                clean = token.replace('+PTX', '').replace('.', '')
                if clean.isdigit():
                    val = int(clean)
                    if val > max_arch:
                        arches.append(max_arch)
                        ptx_arches.add(max_arch)
                    else:
                        arches.append(val)
                        if has_ptx:
                            ptx_arches.add(val)

    if not arches:
        arches = [a for a in (80, 86, 89, 90, 120) if a <= max_arch]

    seen = set()
    for val in arches:
        if val in seen:
            continue
        seen.add(val)
        if val in ptx_arches:
            nvcc_flags.append(f'-gencode=arch=compute_{val},code=compute_{val}')
        else:
            nvcc_flags.append(f'-gencode=arch=compute_{val},code=sm_{val}')
    return nvcc_flags


NVCC_FLAGS = get_nvcc_flags()

setup(
    name='droid_backends',
    ext_modules=[
        CUDAExtension('droid_backends',
            include_dirs=[osp.join(ROOT, 'thirdparty/lietorch/eigen')],
            sources=[
                'src/lib/droid.cpp',
                'src/lib/droid_kernels.cu',
                'src/lib/correlation_kernels.cu',
                'src/lib/altcorr_kernel.cu',
            ],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': list(NVCC_FLAGS),
            }),
        CUDAExtension('mfc_backends',
            sources=[
                'src/lib/mfc_feature_warp.cu',
                'src/lib/mfc_warping.cu',
            ],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': list(NVCC_FLAGS),
            }),
    ],
    cmdclass={'build_ext': BuildExtension}
)
