import os
import os.path as osp
from setuptools import setup
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = osp.dirname(osp.abspath(__file__))


def get_nvcc_flags():
    nvcc_flags = ['-O3']
    # Respect TORCH_CUDA_ARCH_LIST natively through PyTorch's BuildExtension when set
    if os.environ.get('TORCH_CUDA_ARCH_LIST'):
        return nvcc_flags

    arches = []
    if torch.cuda.is_available():
        seen = set()
        for idx in range(max(1, torch.cuda.device_count())):
            major, minor = torch.cuda.get_device_capability(idx)
            arch = f"{major}{minor}"
            if arch not in seen:
                seen.add(arch)
                arches.append(arch)

    if not arches:
        arches = ['80', '86', '89', '90', '120']
        if torch.version.cuda is not None:
            try:
                cuda_ver = tuple(int(x) for x in torch.version.cuda.split('.')[:2])
                if cuda_ver < (12, 8):
                    arches = [a for a in arches if int(a) < 120]
                if cuda_ver < (11, 8):
                    arches = [a for a in arches if int(a) < 89]
            except ValueError:
                pass

    for arch in arches:
        nvcc_flags.append(f'-gencode=arch=compute_{arch},code=sm_{arch}')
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
